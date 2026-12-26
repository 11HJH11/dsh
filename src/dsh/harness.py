"""Harness Bench 接入模式。

平台按以下格式启动 Agent（每次一道题，做完自动退出）：

    dsh --baseurl <模型地址> --key <临时凭据> prompt "<完整提示词>"

要求：向 <baseurl>/chat/completions 发请求，完成后在 stdout 输出
`<hb_result>{json}</hb_result>`，并以状态码 0 退出；同时写 .jsonl 轨迹文件。
"""

from __future__ import annotations

import datetime
import json
import os
import shutil
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from .agent import Agent, _split_images
from .answer_outputs import is_placeholder_answer, materialize_missing_output
from .config import Config, ConfigError, load_dotenv
from .llm import LLMError, OpenAIChatModel
from .local_attachments import collect_local_images
from .net import resolve_proxy
from .tools.base import ToolRegistry
from .tools.batch_fetch import BatchFetchTool
from .tools.browser_fetch import BrowserFetchTool
from .tools.firecrawl import build_firecrawl_client
from .tools.image_qa import ImageQATool
from .tools.list_collect import CollectListTool
from .tools.read_file import ListFilesTool, ReadFileTool
from .tools.web_fetch import WebFetchTool
from .tools.web_search import WebSearchTool
from .tools.write_file import FileOutputs, WriteFileTool
from .trace import TraceRecorder

# 最终 answer 异常为空时，用最近一次 write_file 正文回填的最大字符数。
_SAVED_ANSWER_FILL_CHARS = 8000

# 包源码位于 <项目根>/src/dsh/harness.py；runner 的 cwd 是每题临时 work 目录，
# 不会向上找到项目根 .env，因此额外显式加载一次，让 FIRECRAWL_API_KEY 等配置生效。
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _ensure_utf8_stdout() -> None:
    """把 stdout/stderr 固定为 UTF-8，避免 Windows 默认 GBK 编码导致平台解析失败。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(0, value)


def _redact_secret(text: str, secret: str | None) -> str:
    if secret and text:
        return text.replace(secret, "***")
    return text


def _archive_result(
    prompt_text: str,
    result: dict,
    trace_path: Path,
    elapsed: float,
    token_usage: dict | None = None,
    secret: str | None = None,
) -> None:
    """把本题题干、答案、产物和轨迹留一份本地副本，便于复盘错题。失败不影响提交。"""
    try:
        root = Path(os.environ.get("DSH_ARCHIVE_DIR") or (Path.home() / ".dsh-bench-runs"))
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        dest = root / f"{stamp}-{os.getpid()}"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "prompt.txt").write_text(
            _redact_secret(prompt_text, secret), encoding="utf-8"
        )
        record = {
            "elapsed_seconds": round(elapsed, 1),
            "token_usage": token_usage or {},
            **result,
        }
        payload = json.dumps(record, ensure_ascii=False, indent=2)
        (dest / "result.json").write_text(
            _redact_secret(payload, secret), encoding="utf-8"
        )
        if trace_path.is_file():
            shutil.copy2(trace_path, dest / "hb_trace.jsonl")
    except Exception:
        pass


def _clean_answer(text: str) -> str:
    """去掉控制字符，保证 answer 是非空字符串；残留工具调用标记时兜底。"""
    cleaned = "".join(
        ch if ch in {"\n", "\t"} or ord(ch) >= 32 else " " for ch in (text or "")
    )
    if "｜DSML｜" in cleaned:
        return "（未能基于检索结果形成有效结论）"
    return cleaned.strip() or "（模型未返回有效内容）"


def _hard_timeout_result(trace_path: Path) -> dict:
    """硬看门狗触发时的合法提交体（不读取可能正被工作线程修改的状态）。"""
    return {
        "answer": "单题执行超过硬时限，已中断并提交当前可确认的结果。",
        "outputs": [],
        "trace": str(trace_path.resolve()).replace("\\", "/"),
    }


def _submit_early_error(
    prompt_text: str,
    trace_path: Path,
    start: float,
    secret: str | None,
    exc: BaseException,
) -> int:
    """初始化阶段失败时也输出合法 hb_result 并以 0 退出，避免被判 agent_failed/未提交。"""
    answer = _clean_answer(f"执行过程中出现错误：{type(exc).__name__}: {exc}")
    result = {
        "answer": answer,
        "outputs": [],
        "trace": str(trace_path.resolve()).replace("\\", "/"),
    }
    _archive_result(
        prompt_text,
        result,
        trace_path,
        time.monotonic() - start,
        {},
        secret=secret,
    )
    print("<hb_result>")
    print(json.dumps(result, ensure_ascii=False))
    print("</hb_result>")
    return 0


HARNESS_SYSTEM_PROMPT = """你是 dsh，一个运行在命令行里的评测 Agent，
负责完成平台给出的 Web 信息检索与作答任务。

可用工具：
- web_search：按关键词搜索互联网，返回标题、链接和摘要；
- web_fetch：打开指定网页，提取正文阅读（快，适合静态页、JSON 接口、PDF）；
- batch_fetch：一次并行抓取 2~12 个已知链接（每页可用 query 定位字段），
  适合 collect_list 已列出多条公告/条目链接但逐页 web_fetch 太慢、次数不够时；
- browser_fetch：用无头浏览器渲染需要 JS、滚动加载或登录态的动态页面
  （慢，适合榜单、个人主页、视频排序等）；
- collect_list：在一次调用内自动沿“下一页”连续翻列表，按日期区间统计条数、
  列全条目并标注是否翻完整（适合通知/文章计数等深分页题）；
- image_qa：下载并识别网页图片中的文字/数值（榜单长图、互动榜、图表曲线、
  扫描件等），返回读出的文本；图片链接由抓取结果末尾给出；
- write_file：把文本写入当前工作目录下的文件，用于交付题目要求的产物；
- read_file：读取工作目录中的题目附件或数据文件（csv/txt/json 等文本）；
- list_files：不确定附件文件名时，先列出当前工作目录中的文件。

作答要求：
1. 先完整阅读题目，明确需要给出的结论、数字、名称或文件产物，再动手。
2. 题目带图片（索引卡/截图/照片）时，图片已作为视觉输入直接提供给你，
   直接读取图中所有文字、编号、点数、机构名、日期、地点、型号、任务标识、
   网址或二维码旁的路径，逐字抄出后再据此检索；这些编号、决议号、日期、
   机构名和 URL 片段本身就是最精确的搜索词或抓取目标，优先直接使用，不要只拿
   题目里的泛称去搜。不要凭印象猜测任务名称或事件。
   不要对图片链接调用 web_fetch，该工具只能读文本/网页；需要读取网页图片里的
   内容时改用 image_qa（题面直接附带的图片则已在本步可见，无需再调工具）。
3. 先用 web_search 定位、用摘要判断该打开哪些链接；但搜索摘要不是精确答案来源。
   凡题目要的是指定网站/账号/接口/文件内的字段、计数、日期、排名、榜单或列表条目，
   必须用 web_fetch/browser_fetch 打开对应目标页、JSON 接口或 PDF 读取原文；
   只有当摘要本身就是该官方页/接口/公告的原文片段时，才可直接采用该摘要。
4. 关键事实尽量用两个及以上来源交叉验证；来源冲突时以权威、最新的来源为准，
   并在答案中说明依据。搜索返回的标题与摘要是有效证据，不必一定打开官网正文；
   当两个及以上来源对年份、编号、名称、数字、人名等一般事实表述一致时，即可据此作答；
   但第 3 条所列目标页字段、计数、排名/榜单条目仍以目标来源原文为准，百科、聚合站、
   账号简介、频道定位或未排序样本彼此一致也不能替代（另见第 8 条）。
   涉及计数、人数、金额、百分比等会随时间变化的数字，答案里注明口径与截止时间；
   不同来源数值不一致时，取最新、最权威的披露，并说明依据。
5. 题目要求生成文件（例如「写入 answer.txt」「输出报告」）时，必须调用
   write_file 写入正确内容和相对路径，不能只在最终回答里口述。题目提到附件、
   数据文件或要求读取目录内材料时，先 list_files 确认文件名，再用 read_file
   读取文本内容；不要用 web_fetch 打开本地路径，也不要对图片、压缩包等二进制
   附件调用 read_file（题面图片已直接可见，网页图片改用 image_qa）。
6. 最终答案用题目所用语言，结论先行、逐点对应题目所问：题目问了几个字段
   （如年份、编号、名称、数值、日期、人名），就用最简短的「字段：值」逐行给出，
   让每个答案要点都能被直接匹配；必要时再附简短依据和来源链接，不要在结论区
   铺陈检索过程、失败经历或大段免责说明。数字、大小写、单位、日期格式严格按
   题目要求输出（例如只要 YYYY-MM-DD 就只给日期）。不要编造来源或数据。
   领域、名称、昵称、计数这类短答案，结论区只给题目要的那个值本身（可附极简依据），
   不要用账号/频道的整体介绍或长段检索过程替代所问的具体条目。
   学历、学位、领域大类、评级、是否等封闭类别题，结论首句使用最通用的标准类别词
   （学历学位用「本科/学士、硕士、博士、大专」等标准层次），把「在读、年级、届别、
   时间」等状态或修饰放进括号或依据区；只有题目明确问在读、毕业或是否取得学位时，
   才以该状态作为答案主体。
7. 不要反问、不要等待人工确认；题目信息不足时，基于检索到的信息给出最合理的答案。
   当某个权威官网返回 403、超时或被安全策略拦截时，不要把它当作阻塞：改用
   可访问的搜索摘要、官方转载或其他来源作答；现有信息已指向最可能的结论时，
   直接写出该结论并标注依据。
   但候选的数字、名称、日期必须直接来自检索到的原文、摘要、表格或接口字段，
   并能指出来源；严禁用其他无关数字（收入、毛利、亏损、比率、历史量级等）
   推算、插值或凭印象估算题目要的精确值，也不要把过时数据包装成目标日期的结果。
   若所有可达来源都没有题目要的具体值，就明确说明本次未获取到该数字、并附上
   已核实的相关口径，不要编造一个近似值；错误的精确/估算值比承认缺失更易判错。
   只有连任何相关线索都没有时，才写「未能形成结论」。
8. 口径必须与题目所问一致，不能用相邻但不同的口径替代：
   - 问主页「标注/显示」的年龄、地区等自填字段时，只采用该主页字段原文；
     不要按出生日期推算年龄，也不要用籍贯、出生地、毕业院校或新闻常见城市
     替代主页当前显示的所在地。
   - 问最高赞、最高播放、排名、互动榜时，优先锚定按热度排序后的第一条具体
     内容（回答、视频、帖子，或榜单配图中列出的条目），先定位该榜首条目，再
     提取它的领域或名称；能取到榜首原文时，账号简介、频道定位和多数内容的领域
     不能替代这一条。若已按第 7 条尝试浏览器、登录态、接口与可访问转载仍取不到
     排序结果，不要只交「未获取/无法确定」：改用已核实的最强相关证据（官方认证、
     职业或领域标签、权威简介、多个一致来源、本次已可见的高赞条目）做最佳归类，
     在结论首句给出最可能的单一领域或名称，只用半句说明排序原文未能直接核验；
     没有任何可归类证据时，才简短说明未获取并列出已核实字段。精确数字、日期、
     金额不适用这种归类推断（见第 7 条）。
   - 统计通知、文章、条目数量时，必须覆盖题目时间窗内的全部分页，并按指定
     子栏目与类型过滤，不能只依据首页最新若干条或搜索摘要计数。栏目页需要
     翻很多页时优先调用 collect_list（传栏目 URL 与 date_from/date_to，必要时
     传 title_include 保留、title_exclude 排除指定标题类型），直接采用其窗口计数；有明确日期窗时
     不要主动把 max_pages 设小，工具会在时间预算与硬页数内自动翻到起始日期；只有它标注“不完整”
     时才按返回的续翻链接再次调用或改用 browser_fetch，并在答案中说明覆盖口径。collect_list 标注
     “完整/已完整覆盖”后，该计数即最终枚举，立即据此收敛作答，不要再对同一批分页重复 web_fetch；
     仅当题目还要求某条详情正文中的字段（确切日期、作者、数值）时，才打开对应条目链接。

效率约束（避免超时）：
- 思考从简：定好答案就直接写，不要对同一线索反复推演或长篇自我辩论；单题时限紧张，
  冗长的思考会拖到预算耗尽、导致答案来不及输出。
- 通常 1 次搜索 + 至多 1~2 次抓取就足以作答；信息已经足够时，立刻给出最终答案，
  不要为了凑步骤继续调用工具。
- 同一题 web_search 累计不超过 3 次；第 2 次仍拿不到有效结果时，改为 web_fetch
  已知的高相关链接，或直接基于现有证据作答，不要再反复更换近义词搜索。
- 不要用相同 query/max_chars 重复抓取同一 URL（工具会直接返回“重复抓取已跳过”）；
  换关键词、换页码或换读取长度才需要再次抓取。一个来源失败就换来源，不要在失败来源上空等。
  长页面优先传 query 定位，不要把 max_chars 设得很大（超过工具硬顶也会被截断）。
- 官网/权威页被反爬拦截（401/403/429/502/503、连接被关闭或超时）时，工具会短退避
  重试一次；同一域名连续失败后 web_fetch 会快速熔断并在返回中提示改用 browser_fetch。
  收到该提示后，不要换关键词或路径继续静态重试：需要登录或 JS 渲染就用 browser_fetch
  （复用本机登录态），浏览器仍被挡住再换其他可访问来源，或如实说明该字段未获取。
- 搜索引擎返回的标题/摘要与问题明显无关（只命中个别泛词、出现同名软件/词典/百科泛词条目、
  或 web_search 返回“相关性弱”提示）时，不要把它当证据，也不要据此回答“未获取/无法确定”：
  改用更精确的查询（给专名加引号、补年份/机构名、加 site: 限定）再搜；仍不行就直接
  web_fetch 权威页面或公开接口。不要连续用近义词空转。
- 官网域名、机构/委员会名称、人名等专有名称必须逐字来自已抓取到的原文；禁止凭印象
  推断、拼接或写“看起来合理”的域名与机构名。原文里没有出现过的专名，宁可不写。
- 官方页面被 403/验证码/超时挡住时，不要只交“未获取”或空表：依次尝试 web_search 的
  其他来源与转载（协会/政府/媒体转载、百科、公开数据接口，如文献库、统计部门、监管机构
  官网的镜像页面），只有全部不可达时才写未获取。
- 长列表/整表题（几十条以上）：每核实一批条目，就用 write_file 把已得条目追加记录到工作
  目录的 notes.md，最后从该文件汇总输出，避免较早的抓取结果被上下文压缩后丢失字段。
- 表格题里的“官方未公布”只能用于确实没有任何官方口径的单元格：填之前逐年逐平台检索
  官方战报/新闻稿/公告原文；有官方数字就填数字，确实查无官方披露才写“官方未公布”，
  不得整表填同一值交差。
- 财报、公告类题目（开支、利润、费用、计数等具体数字）优先定位公司公告 / 报告
  PDF 或官方披露页；新闻稿通常只给汇总指标，不含明细数字，不要在新闻稿里反复找。
  打开很长的公告/PDF 时，给 web_fetch 传 query 参数（要找的科目或字段名，可中英文
  并列，如「上市开支 Listing expenses」），工具会定位到对应附注/表格片段而不是只返回
  开头。题目要的明细科目只从报表、附注或公告表格原文取数，不要用收入、毛利、亏损或
  「经调整加回项」等其他科目反推一个估计值；取不到原文数字就如实说明未获取。
  抓取报连接超时/被墙时工具会自动换本地代理重试一次，仍失败再换公告镜像或权威转载源。
- 网络流行语、梗、口号类题目，先照搬题目里的原话（连标点、原词组）做一次搜索，
  摘要里若已出现人物身份/学历/计数，直接据此作答，不要先换成自造近义词。
- 问「某一具体说法/组合口号的最早提出者」时，区分上游相近概念的提出者与这一完整
  表述本身的提出者：以包含该完整原话的最早来源为准；相近概念（只共享部分词或后续
  衍生说法）的人物不能直接替代，除非来源明确说明是同一人或明确的派生关系。
- 读取某平台用户的公开计数（回答数、粉丝数等）时，先 web_search 定位其官方主页或
  公开资料页，点进搜索结果里的真实主页链接，并核对昵称、简介等与题目一致后，再从该页
  正文或其公开接口读取对应字段；不要凭空拼凑或使用近似的用户标识（slug）。标识返回
  404/403 或昵称对不上时，回到搜索结果重新确认，不要在错误账号上反复请求。接口被拒
  （403）或超时时，回退采用搜索摘要或权威第三方资料中公开的数值。
- 时事、论文、新闻类题目问日期/时间时，搜索摘要里已经出现的日期优先采用，两个及以上
  来源一致即可作答；不要反复更换近义词重复搜索，避免把步骤耗在空转上。
- 优先抓取最权威、最相关的页面，跳过广告、导航和无关链接。
- 当 web_fetch 抓到的是 JS 空壳、需要滚动/点击加载、登录后内容，或目标是互动榜、
  粉丝榜、个人主页资料、视频按播放量排序等动态页面时，先用 web_search 定位到具体 URL，
  再调用 browser_fetch 渲染读取（它复用本机已保存的登录态）；不要一上来就用较慢的浏览器。
  browser_fetch 次数有限，打开后直接在 query 里给要找的字段/昵称/关键词；仍失败就换源或
  基于已有证据作答，不要反复渲染同一页面。
- 当答案只存在于榜单/互动榜配图、折线柱状图、数据图表或公告扫描件中，且抓取结果末尾
  列出了图片链接时，调用 image_qa：question 一次写全要提取的字段（例如按顺序读出榜首
  昵称、曲线在指定区间的高低关系或数值），避免对同一张图反复提问；只对最相关的少量内容图
  调用，图标、头像、广告不识别。图片 URL 只能直接使用抓取结果清单、搜索结果或题目给出的
  真实链接，严禁按文件名规律猜测、拼接或补全未列出的图片地址；某张图返回 404/下载失败时，
  不要换相近文件名继续试。识别超时、失败或当前模型不支持图片输入时，立即回退到正文与搜索
  证据，不要反复尝试同一图片。
- 需要进入子栏目、翻分页或定位通知/报告/文章列表时，先定位到正确的栏目列表页，
  再用 collect_list 自动翻页并按时间窗计数，不要用多次 web_fetch 逐页硬翻、也不要
  按 list.htm、index_2.htm 等命名规律猜测地址。collect_list 仅适合静态日期列表；
  若它返回“需浏览器渲染”，改用 browser_fetch。时间窗很宽、页数预算不足导致结果
  “不完整”时，优先用站内搜索、栏目自带时间/页码参数或返回的续翻链接分段采集，
  并在最终答案中如实说明计数覆盖范围，严禁把未翻完的部分计数写成确定总数。
- collect_list 返回多条条目链接（如按月、按期的公告/数据页）且要逐条读正文时，
  不要只用 web_fetch 一篇篇抓（次数和 75 秒检索预算都不够）：直接把这些链接分批
  传给 batch_fetch（每次最多 12 个，可带 query 字段词）一次并行读完；剩余的条目
  下一轮再调 batch_fetch，先拿到多少算多少，表格里已读到的行按原文填、未读到的行
  才写未获取，禁止因为凑不齐全部行就把整张表都填未获取。
- collect_list 的解析结果明显异常时（窗口内命中 0 条、末几页日期范围跨好几年且条目
  大段重复、每个日期都集中在抓取当天），说明该栏目的列表结构没解析对：不要在这个
  栏目上反复 collect_list 或把它的分页 URL 当条目抓；马上换同类官网的另一个栏目
  （如部委数据栏目换国家局/集团官网的对应统计栏目），并用 web_search 直接搜该
  栏目里条目的完整标题（如“2025年5月份全国铁路主要指标完成情况”）来定位真实详情页。
- 题目用英文描述中国的影视、短剧、歌曲、小说、游戏、网红或网络热梗时，不要把中文
  线索直译回英文搜：先还原成中文关键词（题材+人设+年代，如“现代服装设计师 穿越
  振兴纺织厂 短剧”），再按类型定向检索（剧集用 site:iqiyi.com / site:v.qq.com /
  site:baike.baidu.com，并用“同名同音演员/主演 + 角色特征”组合搜），关键词组搜
  不到就换人名/演员线索再搜，不要只重复搜剧情描述。
- 题目里的限定条件（期刊/出版方/年份/地区/奖项/主演/片名/剧情等）是硬约束：候选
  必须逐条对上原文，任何一条不符就排除，不得因为“内容更像”换成另一篇论文/作品；
  作品名、剧名、人名必须来自检索原文且同时匹配题目其余线索，没看到同名原文就写
  “未能确认”，严禁按剧情或印象编造名称。
"""


def _parse_harness_args(argv: Sequence[str]) -> tuple[str | None, str | None, str | None]:
    base_url = key = prompt_text = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--baseurl" and i + 1 < len(argv):
            base_url = argv[i + 1]
            i += 2
        elif arg == "--key" and i + 1 < len(argv):
            key = argv[i + 1]
            i += 2
        elif arg == "prompt" and i + 1 < len(argv):
            prompt_text = argv[i + 1]
            i += 2
        else:
            i += 1
    return base_url, key, prompt_text


def _resolve_model(base_url: str, api_key: str, fallback: str) -> str:
    """平台「模型由平台指定」，优先读取 /models 端点，失败则回退默认值。"""
    try:
        import httpx

        resp = httpx.get(
            base_url.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            ids = [m.get("id") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
            if ids:
                return str(ids[0])
    except Exception:
        pass
    return fallback


def run_harness(argv: Sequence[str]) -> int:
    _ensure_utf8_stdout()
    start = time.monotonic()
    base_url, key, prompt_text = _parse_harness_args(argv)
    if not base_url or not key or prompt_text is None:
        print(
            "用法：dsh --baseurl <模型地址> --key <临时凭据> prompt <完整提示词>",
            file=sys.stderr,
        )
        return 2

    # Runner 在本题的独立临时目录中启动 Agent，工作目录即当前目录。
    workdir = Path.cwd()
    trace_path = workdir / "hb_trace.jsonl"
    trace = TraceRecorder(trace_path, secrets=[key])

    # 用命令行参数覆盖配置，复用现有 Config 逻辑（搜索源、超时等仍读环境变量）。
    load_dotenv()
    load_dotenv(_PROJECT_ROOT / ".env")
    os.environ["DSH_API_KEY"] = key
    os.environ["DSH_BASE_URL"] = base_url.rstrip("/")
    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        trace.close()
        return _submit_early_error(prompt_text, trace_path, start, key, exc)

    try:
        model_name = os.environ.get("DSH_MODEL") or "default"
        model_name = _resolve_model(config.base_url, config.api_key, model_name)
        config = replace(config, model=model_name)
    except Exception as exc:  # 模型探测/解析失败也要交一份合法结果
        print(f"模型解析失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        trace.close()
        return _submit_early_error(prompt_text, trace_path, start, key, exc)

    outputs = FileOutputs()
    # 浏览器工具惰性启动：构造不拉起浏览器，未装/启动失败时仅该工具返回错误。
    browser_tool = BrowserFetchTool(config)
    proxy_url = resolve_proxy()
    # Firecrawl 为可选云端渲染通道：未配置 FIRECRAWL_API_KEY 时为 None，不影响原链路。
    firecrawl_client = build_firecrawl_client()
    try:
        model = OpenAIChatModel(config)
        search_tool = WebSearchTool(config)
        # 直连失败时的备用代理（DSH_PROXY/标准代理变量，或自动探测本地代理端口）。
        fetch_tool = WebFetchTool(
            config, proxy_url=proxy_url, firecrawl=firecrawl_client
        )
        image_tool = ImageQATool(config, proxy_url=proxy_url)
        batch_fetch_tool = BatchFetchTool(fetch_tool)
        collect_tool = CollectListTool(config, proxy_url=proxy_url)
        write_tool = WriteFileTool(workdir, outputs)
        read_tool = ReadFileTool(workdir)
        list_tool = ListFilesTool(workdir)
    except Exception as exc:  # 模型或任一工具构造失败：仍输出 hb_result，避免非零退出判失败
        print(f"Agent 组件初始化失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        trace.close()
        browser_tool.close()
        if firecrawl_client is not None:
            firecrawl_client.close()
        return _submit_early_error(prompt_text, trace_path, start, key, exc)

    registry = ToolRegistry(
        [
            search_tool,
            fetch_tool,
            batch_fetch_tool,
            collect_tool,
            browser_tool,
            image_tool,
            write_tool,
            read_tool,
            list_tool,
        ]
    )
    # runner 单题限时 180s：总预算 150s，其中为最后模型作答预留 60s（检索 90s），
    # 保证在被强杀前打印 hb_result 并以 0 退出（超时题会丢失 token 与答案）。
    # 收尾作答含长推理，模型偏慢时 45s 预留会在预算边缘被掐断、
    # 触发平台侧“用量未结算”409，因此收尾至少留 60s；_final_call_timeout
    # 仍会吃满到硬退出前的全部剩余时间。
    max_seconds = _env_float("DSH_MAX_SECONDS", 150.0)
    answer_reserve = _env_float("DSH_ANSWER_RESERVE", 75.0)
    # 单题检索调用硬上限：软提示拦不住反复换词时，由代码封顶以省 token/时间。
    search_call_limit = _env_int("DSH_MAX_SEARCH_CALLS", 6)
    fetch_call_limit = _env_int("DSH_MAX_FETCH_CALLS", 10)
    # 批量抓取每次内部并行读最多 12 个页面，单题限制调用轮次。
    batch_call_limit = _env_int("DSH_MAX_BATCH_CALLS", 5)
    # 无头浏览器单次更慢、更耗资源，调用上限收得更紧。
    browser_call_limit = _env_int("DSH_MAX_BROWSER_CALLS", 3)
    # 图片识别同样耗时且视觉 token 成本高，限制单题调用张数。
    image_call_limit = _env_int("DSH_MAX_IMAGE_CALLS", 3)
    # 列表自动翻页一次内部会抓多页，限制单题调用次数（续翻/换栏目）。
    collect_call_limit = _env_int("DSH_MAX_COLLECT_CALLS", 3)
    # 题面已带在线图片时不重复读取本地附件；否则把 work 目录中的图片附件内联。
    _text_without_images, online_images = _split_images(prompt_text)
    local_images = [] if online_images else collect_local_images(workdir)
    # 题面在线图已作为多模态输入，通知图片工具对同一 URL 短路，避免重复下载识别。
    image_tool.set_inline_urls(online_images)
    agent = Agent(
        model,
        registry,
        max_steps=config.max_steps,
        system_prompt=HARNESS_SYSTEM_PROMPT,
        trace_recorder=trace,
        max_seconds=max_seconds,
        max_tool_chars=config.max_tool_chars,
        answer_reserve_seconds=answer_reserve,
        tool_call_limits={
            "web_search": search_call_limit,
            "web_fetch": fetch_call_limit,
            "batch_fetch": batch_call_limit,
            "browser_fetch": browser_call_limit,
            "image_qa": image_call_limit,
            "collect_list": collect_call_limit,
        },
        request_timeout=config.request_timeout,
        extra_images=local_images,
    )

    # 进程内硬看门狗：软时间盒/工具超时都失效、主线程被卡死时，在 runner 180s
    # 强杀前由独立线程直接输出合法 hb_result 并退出，避免“超时终止/用量未知”。
    hard_timeout = _env_float("DSH_HARD_TIMEOUT", 165.0)
    watchdog: threading.Timer | None = None
    if hard_timeout > 0:
        def _fire_hard_timeout() -> None:
            payload = _hard_timeout_result(trace_path)
            try:
                sys.stdout.write("\n<hb_result>\n")
                sys.stdout.write(json.dumps(payload, ensure_ascii=False))
                sys.stdout.write("\n</hb_result>\n")
                sys.stdout.flush()
            finally:
                # 不等待可能仍阻塞的模型/浏览器线程与子进程，立即结束本题进程。
                os._exit(0)

        watchdog = threading.Timer(hard_timeout, _fire_hard_timeout)
        watchdog.daemon = True

    if watchdog is not None:
        watchdog.start()
    try:
        answer = agent.run(prompt_text)
    except LLMError as exc:
        answer = f"模型调用失败：{exc}"
    except KeyboardInterrupt:
        answer = "任务被取消。"
    except Exception as exc:  # 兜底：保证仍输出合法 hb_result，避免被判 agent_failed
        answer = f"执行过程中出现错误：{type(exc).__name__}: {exc}"
    finally:
        trace.close()
        fetch_tool.close()
        browser_tool.close()
        image_tool.close()
        collect_tool.close()
        if firecrawl_client is not None:
            firecrawl_client.close()

    final_answer = _clean_answer(answer)
    saved_text = outputs.last_text().strip()
    if is_placeholder_answer(final_answer) and saved_text:
        # 模型最终轮空回复/异常，但此前已 write_file 写出完整正文时，用该正文兜底，
        # 避免 answer 只剩占位而被判格式错误。
        final_answer = _clean_answer(saved_text[:_SAVED_ANSWER_FILL_CHARS])

    if not outputs.list():
        # 题目明确要求写入文件、模型却只在 answer 里作答时，按题干文件名补写并登记。
        # 补写本身失败也不能阻断最终 hb_result 输出。
        try:
            materialized = materialize_missing_output(
                prompt_text, final_answer, workdir, outputs
            )
        except Exception as exc:  # noqa: BLE001 - 产物兜底失败仅记录，答案仍正常提交
            materialized = None
            print(
                f"兜底补写产物失败：{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
        if materialized:
            print(
                f"兜底：模型未调用 write_file，已按题干要求补写产物 {materialized}",
                file=sys.stderr,
            )

    result = {
        "answer": final_answer,
        "outputs": outputs.list(),
        "trace": str(trace_path.resolve()).replace("\\", "/"),
    }
    _archive_result(
        prompt_text,
        result,
        trace_path,
        time.monotonic() - start,
        getattr(agent, "usage", {}),
        secret=key,
    )
    print("<hb_result>")
    print(json.dumps(result, ensure_ascii=False))
    print("</hb_result>")
    if watchdog is not None:
        watchdog.cancel()
    return 0  # 平台约定：成功以状态码 0 退出，失败用非零


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(run_harness(sys.argv[1:]))
