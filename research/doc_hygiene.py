# -*- coding: utf-8 -*-
import io, json, os, re, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.abspath(__file__))
DEVLOG_BYTE_BUDGET = 80 * 1024
DEVLOG_ITER_BUDGET = 15
STATE_KEYS_V2 = {'schema_version','schema_rules','project','coupled_executor','champion_file',
                 'champion_policy','scaffolding_created_on','iteration','last_run_utc',
                 'run_in_progress','parity_anchor','monitor_inputs_baseline','cumulative',
                 'runs','iterations','notes'}

def check_devlog_budget(nbytes, n_iters):
    if n_iters > DEVLOG_ITER_BUDGET:
        return ('WARN', 'DEVLOG %d 趟,超過 %d 趟 → 依維護紀律⑤ 刪最舊條目(留在 git)' % (n_iters, DEVLOG_ITER_BUDGET))
    if nbytes > DEVLOG_BYTE_BUDGET:
        return ('WARN', 'DEVLOG %dB,超過 %dB,但條目只有 %d 趟 → 不要再刪條目;多半是待改進池太長,清不清 done 項由使用者決定'
                % (nbytes, DEVLOG_BYTE_BUDGET, n_iters))
    return ('OK', 'active %dB / %d 趟' % (nbytes, n_iters))

def check_pool_singleton(n_canonical, n_legacy_pool):
    if n_canonical == 1 and n_legacy_pool == 0:
        return ('OK', 'canonical 池唯一')
    if n_canonical == 0:
        return ('WARN', 'active 無 canonical 池標頭')
    return ('WARN', '池碎片化:canonical=%d, 其他待改進區=%d(應 1/0)' % (n_canonical, n_legacy_pool))

def check_state_keys(keys):
    extra = sorted(set(keys) - STATE_KEYS_V2)
    if extra:
        return ('WARN', 'state 頂層新增鍵(違 schema_rules):%s' % extra)
    return ('OK', '頂層鍵 ⊆ v2 白名單')

def check_root_baks(names):
    off = sorted(n for n in names if re.search(r'\bbak\b|\.bak|iter\d+bak', n))
    if off:
        return ('WARN', '根目錄殘留備份(git 已取代;沒進版控的放 backups/):%s' % off[:5])
    return ('OK', '根目錄無散落備份')

def classify(statuses):
    st = [s for s, _ in statuses]
    assert all(s in ('OK','WARN','ERROR') for s in st), 'unknown status'
    return 'ERROR' if 'ERROR' in st else ('WARN' if 'WARN' in st else 'OK')

def gather(root=ROOT):
    res = []
    def add(name, fn):
        try:
            res.append((name,) + fn())
        except Exception as e:
            res.append((name, 'ERROR', '%s: %s' % (type(e).__name__, e)))
    def devlog():
        s = open(os.path.join(root, 'DEVLOG.md'), encoding='utf-8').read()
        n_it = len(re.findall(r'^## 迭代 #\d+', s, re.M))
        return check_devlog_budget(len(s.encode('utf-8')), n_it)
    def pool():
        s = open(os.path.join(root, 'DEVLOG.md'), encoding='utf-8').read()
        heads = [l for l in s.split('\n') if l.startswith('## 待改進')]
        can = sum(1 for l in heads if 'canonical' in l)
        return check_pool_singleton(can, len(heads) - can)
    def alerts():
        s = open(os.path.join(root, 'DEVLOG.md'), encoding='utf-8').read()
        return ('OK','Standing Alerts 區存在') if '## Standing Alerts' in s else ('WARN','缺 Standing Alerts 區')
    def state():
        d = json.load(open(os.path.join(root, 'iteration_state.json'), encoding='utf-8'))
        if d.get('schema_version') != 2:
            return ('WARN', 'state schema_version != 2')
        if not isinstance(d.get('iteration'), int):
            return ('ERROR', 'iteration 非 int')
        return check_state_keys(d.keys())
    def rip():
        d = json.load(open(os.path.join(root, 'iteration_state.json'), encoding='utf-8'))
        v = d.get('run_in_progress')
        return ('OK','無滯留 run_in_progress') if v in (None,'',{}) else ('WARN','run_in_progress 滯留:%s(上趟未清或並行中)' % v)
    def baks():
        return check_root_baks(os.listdir(root))
    def index():
        ro = os.path.join(root, 'research_out')
        reps = sorted(f for f in os.listdir(ro) if f.startswith('auto_improve_report'))
        if not reps:
            return ('OK', '無報告')
        ip = os.path.join(ro, 'report_index.md')
        if not os.path.exists(ip):
            return ('WARN', '缺 research_out/report_index.md(可 --write-index 生成)')
        return ('OK','索引含最新報告') if reps[-1] in open(ip, encoding='utf-8').read() else ('WARN','report_index.md 未含最新報告 %s(可 --write-index)' % reps[-1])
    for nm, fn in [('devlog_budget',devlog),('pool_singleton',pool),('standing_alerts',alerts),
                   ('state_schema',state),('run_in_progress',rip),
                   ('root_baks',baks),('report_index',index)]:
        add(nm, fn)
    return res

def write_index(root=ROOT):
    ro = os.path.join(root, 'research_out')
    reps = sorted(f for f in os.listdir(ro) if f.startswith('auto_improve_report'))
    mons = sorted(f for f in os.listdir(ro) if f.startswith('lane_monitor') and f.endswith('.json'))
    L = ['# research_out 報告索引(doc_hygiene --write-index 自動生成,勿手編)', '']
    L += ['## auto_improve_report(每趟交付)'] + ['- %s' % f for f in reps]
    L += ['', '## lane_monitor(權威 CI-2 快照)'] + ['- %s' % f for f in mons]
    p = os.path.join(ro, 'report_index.md')
    with open(p + '.NEW', 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')
    os.replace(p + '.NEW', p)
    return p, len(reps), len(mons)

def selftest():
    cases = [
        (check_devlog_budget(1000, 3)[0], 'OK'), (check_devlog_budget(90*1024, 3)[0], 'WARN'),
        (check_devlog_budget(1000, 16)[0], 'WARN'),
        ('刪最舊條目' in check_devlog_budget(90*1024, 16)[1], True),
        ('不要再刪條目' in check_devlog_budget(90*1024, 15)[1], True),
        (check_pool_singleton(1, 0)[0], 'OK'), (check_pool_singleton(0, 0)[0], 'WARN'),
        (check_pool_singleton(1, 2)[0], 'WARN'), (check_pool_singleton(2, 0)[0], 'WARN'),
        (check_state_keys(list(STATE_KEYS_V2))[0], 'OK'),
        (check_state_keys(list(STATE_KEYS_V2) + ['iter48_track_c'])[0], 'WARN'),
        (check_root_baks(['a.py','b.md'])[0], 'OK'), (check_root_baks(['x.iter9bak'])[0], 'WARN'),
        (classify([('OK','')]), 'OK'), (classify([('OK',''),('WARN','')]), 'WARN'),
        (classify([('WARN',''),('ERROR','')]), 'ERROR'), (classify([]), 'OK'),
    ]
    bad = [(i, g, w) for i, (g, w) in enumerate(cases) if g != w]
    print('selftest: %d/%d 通過' % (len(cases) - len(bad), len(cases)))
    for i, g, w in bad:
        print('  FAIL case %d: got %s want %s' % (i, g, w))
    return not bad

if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(0 if selftest() else 1)
    if '--write-index' in sys.argv:
        print('index written: %s (%d reports, %d monitors)' % write_index())
    rs = gather()
    print('=' * 60); print(' doc_hygiene — 文件衛生(alert-only,不守門)'); print('=' * 60)
    for name, st, msg in rs:
        print('  [%-5s] %-16s %s' % (st, name, msg))
    v = classify([(s, m) for _, s, m in rs])
    print('-' * 60); print('  判決: %s' % v)
    sys.exit(1 if v == 'ERROR' else 0)
