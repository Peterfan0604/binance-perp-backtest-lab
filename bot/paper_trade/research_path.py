# -*- coding: utf-8 -*-
import os
import sys

ENV_VAR = "QR_RESEARCH_DIR"

MARKER = "qr_core.py"

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)

_COMMON = os.path.normpath(os.path.join(_REPO, *([os.pardir] * 4)))

DEFAULT_RESEARCH_DIR = os.path.normpath(os.path.join(
    _COMMON, "Documents", "Claude", "Projects",
    "Financial Analysis", "binanceTradeGUI", "backtst"))

_ERR = (
    u"\n"
    u"找不到 research 端目錄。\n"
    u"  嘗試的路徑 : %s\n"
    u"  來源       : %s\n"
    u"  缺少錨點檔 : %s\n"
    u"\n"
    u"  bot 的訊號/出場/sizing 唯一真相(qr_core.py、qr_data.py、qr_strategies.py)\n"
    u"  住在 binanceTradeGUI/backtst,與本 repo 分屬兩棵不同的樹。\n"
    u"\n"
    u"  修法:設環境變數 %s 指向該目錄。\n"
    u"    Windows :  set %s=D:\\path\\to\\binanceTradeGUI\\backtst\n"
    u"    bash    :  export %s=/path/to/binanceTradeGUI/backtst\n"
)


def resolve(check=True):
    env = os.environ.get(ENV_VAR)
    d = os.path.normpath(env) if env else DEFAULT_RESEARCH_DIR
    if check and not os.path.isfile(os.path.join(d, MARKER)):
        src = ("環境變數 %s" % ENV_VAR) if env else "相對 __file__ 的預設值"
        raise SystemExit(_ERR % (d, src, MARKER, ENV_VAR, ENV_VAR, ENV_VAR))
    return d


def ensure_on_syspath():
    d = resolve()
    if d not in sys.path:
        sys.path.insert(0, d)
    return d


def research_file(*parts):
    return os.path.join(resolve(), *parts)


def _selftest():
    fails, npass = [], [0]

    def ok(cond, msg):
        if cond:
            npass[0] += 1
        else:
            fails.append(msg)

    saved = os.environ.pop(ENV_VAR, None)
    try:
        ok(os.path.isabs(DEFAULT_RESEARCH_DIR), "預設值應為絕對路徑(由相對推導而來)")
        ok(_COMMON == os.path.normpath(os.path.join(_REPO, "..", "..", "..", "..")),
           "共同祖先應是 repo 根往上 4 層")

        d = resolve(check=False)
        ok(d == DEFAULT_RESEARCH_DIR, "無環境變數時應回預設值")
        marker_here = os.path.isfile(os.path.join(d, MARKER))
        ok(marker_here, "本機應找得到錨點檔 %s(找不到代表 research 端搬家了)" % MARKER)

        if marker_here:
            try:
                resolve(check=True)
                npass[0] += 1
            except SystemExit as e:
                fails.append("錨點檔存在時 resolve() 不該拋 SystemExit:%s" % e)

        os.environ[ENV_VAR] = os.path.join(_REPO, "__definitely_not_here__")
        try:
            resolve(check=True)
            fails.append("★指向不存在的目錄時,resolve() 必須拋 SystemExit(不得靜默)")
        except SystemExit as e:
            ok(ENV_VAR in str(e), "SystemExit 訊息必須告訴使用者怎麼修(要提到 %s)" % ENV_VAR)
            ok(MARKER in str(e), "SystemExit 訊息應指出缺少哪個錨點檔")

        os.environ[ENV_VAR] = _HERE
        ok(os.path.isdir(_HERE) and not os.path.isfile(os.path.join(_HERE, MARKER)),
           "負控前提:paper_trade 存在且不含 qr_core.py")
        try:
            resolve(check=True)
            fails.append("★負控:目錄存在但缺錨點檔時,resolve() 仍必須拋 SystemExit")
        except SystemExit:
            npass[0] += 1

        os.environ[ENV_VAR] = os.path.join(_REPO, "__definitely_not_here__")
        try:
            resolve(check=False)
            npass[0] += 1
        except SystemExit:
            fails.append("check=False 不該校驗、不該拋")

        os.environ[ENV_VAR] = _HERE
        ok(resolve(check=False) == _HERE, "環境變數必須蓋過預設值")
    finally:
        os.environ.pop(ENV_VAR, None)
        if saved is not None:
            os.environ[ENV_VAR] = saved

    if fails:
        print("research_path selftest: FAIL (%d 不過 / %d 通過)" % (len(fails), npass[0]))
        for f in fails:
            print("  X " + f)
        return 1
    print("research_path selftest: %d/%d 通過" % (npass[0], npass[0]))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    print(resolve())
