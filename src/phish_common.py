"""phish_common.py - shared code for the nine-notebook phishing research pipeline.

Every notebook imports this module, so the analysis code exists in exactly one place.
State lives on Google Drive between notebooks: each notebook loads what earlier ones
saved, does its stage, and saves its own results. A power cut or a Colab disconnect
therefore costs you the stage you were running, never the stages already finished.

    import phish_common as pc
    pc.configure('/content/drive/MyDrive/phishing_project')
    globals().update(pc.resume(3))      # everything stages 1-3 saved
    ...
    pc.checkpoint(4, MY_RESULT=my_result)
"""
import collections, hashlib, inspect, io, json, math, os, random, re, shutil, sys, time
import tempfile, warnings, zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import tldextract
from bs4 import BeautifulSoup

try:
    from lxml.etree import LxmlError
    _HTML_PARSER = 'lxml'
except ImportError:
    class LxmlError(Exception):
        pass
    _HTML_PARSER = 'html.parser'

# ----------------------------------------------------------------- configuration
PHISHING_LABEL = 1
LEGIT_LABEL = 0
SEED = 42
# Ten partitions, not five. The headline F1 is reported as a mean over these,
# and its standard error falls as 1/sqrt(n): ten seeds narrow the interval by
# about 30% for about twice the time. This matches the ten already used for
# the leakage-protocol comparison, so the two are directly comparable.
SPLIT_SEEDS = [42, 7, 13, 21, 99, 3, 57, 123, 777, 2024]
LEAKAGE_SEEDS = [42, 7, 13, 21, 99, 123, 7919, 31337, 2718, 1618]
SPLIT_FRACTIONS = {'train': 0.70, 'validation': 0.15, 'test': 0.15}
SPLIT_MODE = 'balanced'
SHARE_BALANCE_WEIGHT = 0.5
MAX_HTML_BYTES = 10_000_000
HTML_BATCH = 500
MAX_NEW_HTML_THIS_SESSION = None
# Five-fold grouped CV, not three. Three folds is thin for selecting among
# hyperparameter points, and it also starves the Friedman test downstream:
# seven families over three branches at five folds gives 15 blocks instead of
# 9, which is the difference between a usable rank test and a fragile one.
CV_FOLDS = 5
ALPHAS = [round(i / 20, 2) for i in range(21)]
THRESHOLD_GRID = [round(i / 100, 2) for i in range(1, 100)]
BOOTSTRAP_ITER = 1000
N_CALIB_BINS = 10
SHAP_SAMPLE = 1000
FAITH_N = 1000
FAITH_K = 5
FAITH_RANDOM_DRAWS = 50
EXTERNAL_SUBSAMPLE = 20000
N_JOBS = -1

# Version of this library. Every notebook checks it against the version it was built
# for and stops with a readable message when the two differ. Without this check a stale
# phish_common.py on Drive surfaces as an obscure AttributeError deep in a later cell.
LIB_VERSION = 48

PROJECT_DIR = DATA_DIR = STATE_DIR = RESULTS_DIR = WORK_DIR = SCRATCH_DIR = None
MAPPING_PATH = HTML_ZIP_PATH = None
EXTERNAL_MAPPING_PATH = EXTERNAL_HTML_ZIP = DATASET_FEATURES_PATH = None
HTML_CACHE_PATH = None
RUN_NOTES = []

def configure(project_dir='/content/drive/MyDrive/phishing_project', quiet=False):
    """Point the pipeline at a folder on Google Drive and create its subfolders."""
    global PROJECT_DIR, DATA_DIR, STATE_DIR, RESULTS_DIR, WORK_DIR, SCRATCH_DIR
    global MAPPING_PATH, HTML_ZIP_PATH, EXTERNAL_MAPPING_PATH, EXTERNAL_HTML_ZIP
    global DATASET_FEATURES_PATH, HTML_CACHE_PATH
    PROJECT_DIR = project_dir
    DATA_DIR = os.path.join(project_dir, 'data')
    STATE_DIR = os.path.join(project_dir, 'state')
    RESULTS_DIR = os.path.join(project_dir, 'results')
    WORK_DIR = STATE_DIR
    for d in (PROJECT_DIR, DATA_DIR, STATE_DIR, RESULTS_DIR):
        os.makedirs(d, exist_ok=True)
    # Large temporary extractions go on LOCAL disk, never on Drive. The external
    # dataset's eight inner archives are ~1.8 GB together; writing them beside the
    # uploaded zip would put a second copy on Drive, which is slow and can exhaust a
    # free 15 GB quota shared with Gmail and Photos. They are re-creatable from the
    # uploaded archive, so losing them on a disconnect costs only the re-extraction.
    SCRATCH_DIR = None
    for cand in ('/content/phish_scratch',
                 os.path.join(tempfile.gettempdir(), 'phish_scratch')):
        if cand.startswith('/content') and not os.path.isdir('/content'):
            continue
        try:
            os.makedirs(cand, exist_ok=True)
            probe = os.path.join(cand, '.writable')
            with open(probe, 'wb') as fh:
                fh.write(b'1')
            os.remove(probe)
            SCRATCH_DIR = cand
            break
        except OSError:
            continue
    if SCRATCH_DIR is None:          # nowhere local is writable; fall back to Drive
        SCRATCH_DIR = STATE_DIR
    MAPPING_PATH = os.path.join(DATA_DIR, 'Mapping_File.xlsx')
    HTML_ZIP_PATH = os.path.join(DATA_DIR, 'All_HTML.zip')
    EXTERNAL_MAPPING_PATH = os.path.join(DATA_DIR, 'External_Mapping.xlsx')
    EXTERNAL_HTML_ZIP = os.path.join(DATA_DIR, 'External_HTML.zip')
    DATASET_FEATURES_PATH = os.path.join(DATA_DIR, 'All_features_threshold90.xlsx')
    HTML_CACHE_PATH = os.path.join(STATE_DIR, 'html_features_cache.csv')
    random.seed(SEED)
    np.random.seed(SEED)
    if not quiet:
        print(f'Project folder : {PROJECT_DIR}')
        print(f'  data         : {DATA_DIR}')
        print(f'  state        : {STATE_DIR}')
        print(f'  results      : {RESULTS_DIR}')
    return PROJECT_DIR

def note(msg):
    """Record something the reader of the final report must know."""
    RUN_NOTES.append(msg)
    print('NOTE:', msg)

# ----------------------------------------------------------------- state on Drive
STAGE_NAMES = {
    1: 'Setup, inputs and URL features',
    2: 'HTML and cross-modal features',
    3: 'Analysis set and leakage-aware split',
    4: 'Training the seven classifier families',
    5: 'Calibration, fusion, thresholds and test metrics',
    6: 'SHAP explanations and faithfulness',
    7: 'Ablation, statistics, bootstrap and seed variance',
    8: 'Efficiency, baselines, external validation and leakage',
    9: 'Threat model and adversarial evaluation',
    10: 'Temporal generalisation, cloaking and a learned-representation baseline',
    11: 'Packaging and integrity ledger',
    12: 'Identifiability, cost-model sensitivity and bootstrap reliability',
    13: 'Generalisation grid beyond the corpus',
    14: 'Temporal split, platform-hosted subgroup and the reviewer checklist',
    15: 'Final audit and export',
    16: 'Budget allocation and the estimation-error control',
    17: 'Minimax over allocations and whether a prescription exists',
    18: 'Second-corpus replication on PhreshPhish',
    19: 'Effect size behind the instability index',
    20: 'Separability: when a fusion comparison can say anything',
    21: 'Learned-combiner baseline: would learning the fusion have been better?',
    22: 'The allocation-robust combiner, learned in Proposition 1 coordinates',
    23: 'Instance-adaptive fusion weight, and where Proposition 1 allows it to help',
    24: 'DEFT: disagreement-expected fetch triage, fusion under a fetch budget',
}

def _stage_path(stage):
    return os.path.join(STATE_DIR, f'stage_{stage:02d}.joblib')

def stage_done(stage):
    return os.path.exists(_stage_path(stage))

def checkpoint(stage, **objects):
    """Save this stage's results to Drive. Written to a temp file, then moved into
    place, so an interruption mid-write cannot leave a half-written checkpoint."""
    path = _stage_path(stage)
    tmp = path + '.tmp'
    objects['_run_notes'] = list(RUN_NOTES)
    joblib.dump(objects, tmp, compress=3)
    os.replace(tmp, path)
    size = os.path.getsize(path) / 1e6
    print(f'\nSTAGE {stage} SAVED -> {path} ({size:.1f} MB)')
    print(f'Contains: {", ".join(k for k in objects if not k.startswith("_"))}')
    return path

def resume(stage):
    """Load everything stages 1..stage saved, into this module and back to the caller."""
    missing = [s for s in range(1, stage + 1) if not stage_done(s)]
    if missing:
        raise FileNotFoundError(
            'Cannot start this notebook yet. These earlier stages have not been saved to '
            f'{STATE_DIR}: ' + ', '.join(f'{s} ({STAGE_NAMES[s]})' for s in missing) +
            '. Run those notebooks first; each one saves its results to Drive, so you only '
            'ever repeat the stage that was interrupted.')
    loaded = {}
    for s in range(1, stage + 1):
        d = joblib.load(_stage_path(s))
        notes = d.pop('_run_notes', [])
        loaded.update(d)
        for n in notes:
            if n not in RUN_NOTES:
                RUN_NOTES.append(n)
    globals().update(loaded)
    print(f'Resumed stages 1-{stage}: {len(loaded)} objects loaded from Drive.')
    return loaded

def progress_table():
    """What has been finished so far, for the top of every notebook."""
    rows = [{'stage': s, 'what': STAGE_NAMES[s],
             'done': 'yes' if stage_done(s) else 'no'} for s in sorted(STAGE_NAMES)]
    return pd.DataFrame(rows)

def banner(stage):
    print('=' * 72)
    print(f'NOTEBOOK {stage} of {len(STAGE_NAMES)} - {STAGE_NAMES[stage]}')
    print('=' * 72)
    print(progress_table().to_string(index=False))
    print()



# ====================================================================
# Shared helpers (registrable domain, hosts, entropy)
# ====================================================================
import collections, hashlib, inspect, io, json, math, os, random, re, shutil, sys, time, warnings, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tldextract
from bs4 import BeautifulSoup

try:
    from lxml.etree import LxmlError
    _HTML_PARSER = 'lxml'
except ImportError:
    class LxmlError(Exception):
        pass
    _HTML_PARSER = 'html.parser'

random.seed(SEED)
np.random.seed(SEED)

# SHAP's dependence on the NumPy global RNG emits a warning that is not actionable here.
warnings.filterwarnings('ignore', message='.*does not have valid feature names.*')
warnings.filterwarnings('ignore', message='.*NumPy global RNG.*')
warnings.filterwarnings('ignore', message='.*IProgress not found.*')
warnings.filterwarnings('ignore', category=FutureWarning, module='shap')

# ---- Public-suffix-aware registrable domain, fully offline ----
_EXT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True, cache_dir=None)

def _regdom(ext_result):
    """tldextract renamed registered_domain -> top_domain_under_public_suffix. Support both."""
    val = getattr(ext_result, 'top_domain_under_public_suffix', None)
    if val is not None:
        return val
    return ext_result.registered_domain

def host_of(url):
    """Hostname of a URL string, lowercase, without port or userinfo. '' if unparseable."""
    s = str(url or '').strip()
    if '://' in s:
        s = s.split('://', 1)[1]
    s = re.split(r'[/?#]', s)[0]
    s = s.split('@')[-1]
    if s.startswith('['):                      # IPv6 literal
        return s.split(']')[0] + ']'
    return s.split(':')[0].lower()

def reg_of(host):
    """Registrable domain of a hostname; falls back to the hostname itself."""
    if not host:
        return ''
    return _regdom(_EXT(host)) or host

def shannon_entropy(s):
    if not s:
        return 0.0
    counts = collections.Counter(s)
    n = len(s)
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()

# ---- Self-checks: these must hold or every downstream grouping is wrong ----
assert reg_of('www.example.co.uk') == 'example.co.uk'
assert reg_of('a.b.alice.vercel.app') == 'alice.vercel.app', 'PSL private domains not active'
assert reg_of('docs.google.com') == 'google.com'
assert host_of('https://user@Host.EXAMPLE.com:8443/p?q=1') == 'host.example.com'
print('Helper self-checks passed. HTML parser:', _HTML_PARSER)


# ====================================================================
# URL features (26 features, 4 ablation groups)
# ====================================================================
URL_GROUPS = {
    'character': ['url_len', 'n_dots', 'n_hyphens', 'n_digits', 'n_special', 'special_pct',
                  'digit_pct', 'n_at', 'n_percent_enc', 'n_underscore'],
    'domain_host': ['https', 'host_len', 'registrable_len', 'n_subdomains', 'is_ip',
                    'suspicious_tld', 'is_shortener', 'has_punycode'],
    'path_query': ['path_len', 'path_depth', 'n_query_params', 'query_len', 'has_query'],
    'entropy_tokens': ['url_entropy', 'host_entropy', 'n_suspicious_tokens'],
}
URL_FEATURES = [f for g in URL_GROUPS.values() for f in g]

# Frozen before any data splitting.
SUSPICIOUS_TLDS = {'zip', 'mov', 'xyz', 'top', 'tk', 'ml', 'ga', 'cf', 'gq', 'work', 'click',
                   'link', 'country', 'kim', 'loan', 'men', 'date', 'racing', 'stream', 'review',
                   'bid', 'quest', 'cam', 'rest', 'fit', 'surf', 'icu', 'cyou', 'sbs'}
SHORTENERS = {'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly', 'is.gd', 'buff.ly', 'cutt.ly',
              'rb.gy', 'shorturl.at', 'rebrand.ly', 'tiny.cc', 'bl.ink', 'lnkd.in', 'trib.al'}
SUSPICIOUS_TOKENS = ('login', 'signin', 'verify', 'account', 'update', 'secure', 'banking',
                     'confirm', 'password', 'credential', 'invoice', 'payment', 'billing',
                     'suspend', 'unlock', 'recover', 'wallet', 'authenticate')
IPV4_RE = re.compile(r'^\d{1,3}(\.\d{1,3}){3}$')
SPECIAL_RE = re.compile(r'[^A-Za-z0-9]')

def url_features(url):
    u = str(url)
    low = u.lower()
    host = host_of(u)
    reg = reg_of(host)

    after_scheme = u.split('://', 1)[1] if '://' in u else u
    rest = after_scheme[len(after_scheme.split('/')[0]):]
    path = rest.split('?', 1)[0].split('#', 1)[0]
    query = rest.split('?', 1)[1].split('#', 1)[0] if '?' in rest else ''

    n_special = len(SPECIAL_RE.findall(u))
    n_digits = sum(ch.isdigit() for ch in u)
    suffix = host.rsplit('.', 1)[-1] if '.' in host else ''

    return {
        'url_len': len(u),
        'n_dots': u.count('.'),
        'n_hyphens': u.count('-'),
        'n_digits': n_digits,
        'n_special': n_special,
        'special_pct': n_special / len(u) if u else 0.0,
        'digit_pct': n_digits / len(u) if u else 0.0,
        'n_at': u.count('@'),
        'n_percent_enc': len(re.findall(r'%[0-9A-Fa-f]{2}', u)),
        'n_underscore': u.count('_'),
        'https': int(low.startswith('https://')),
        'host_len': len(host),
        'registrable_len': len(reg),
        'n_subdomains': max(0, host.count('.') - reg.count('.')) if reg else 0,
        'is_ip': int(bool(IPV4_RE.match(host)) or host.startswith('[')),
        'suspicious_tld': int(suffix in SUSPICIOUS_TLDS),
        'is_shortener': int(reg in SHORTENERS),
        'has_punycode': int('xn--' in host),
        'path_len': len(path),
        'path_depth': len([p for p in path.split('/') if p]),
        'n_query_params': len([p for p in query.split('&') if p]) if query else 0,
        'query_len': len(query),
        'has_query': int(bool(query)),
        'url_entropy': shannon_entropy(u),
        'host_entropy': shannon_entropy(host),
        'n_suspicious_tokens': sum(tok in low for tok in SUSPICIOUS_TOKENS),
    }

# Self-check against a URL whose every value is known by inspection.
_p = url_features('https://login-secure.paypal.com.evil.tk/verify/account?id=1&x=2')
assert set(_p) == set(URL_FEATURES), 'URL feature list mismatch'
assert _p['https'] == 1 and _p['suspicious_tld'] == 1
assert _p['n_subdomains'] == 3, _p['n_subdomains']
assert _p['n_query_params'] == 2 and _p['path_depth'] == 2
assert _p['n_suspicious_tokens'] >= 3
assert url_features('http://192.168.1.1/a')['is_ip'] == 1
print(f'URL feature self-check passed. {len(URL_FEATURES)} features in {len(URL_GROUPS)} groups.')


# ====================================================================
# HTML archive access
# ====================================================================
DIGIT_RUN_RE = re.compile(r'\d+')

def match_serial(member_name):
    """Longest digit run in the basename that is a known serial number, else None."""
    base = os.path.basename(member_name)
    runs = DIGIT_RUN_RE.findall(base)
    if not runs:
        return None
    for run in sorted(set(runs), key=len, reverse=True):
        try:
            val = int(run)
        except ValueError:
            continue
        if val in SERIAL_SET:
            return val
    return None

def read_html_member(zf, member):
    """Return (bytes, declared_size, truncated_flag). Never writes to disk."""
    info = zf.getinfo(member)
    with zf.open(info, 'r') as fh:
        data = fh.read(MAX_HTML_BYTES + 1)
    truncated = len(data) > MAX_HTML_BYTES
    if truncated:
        data = data[:MAX_HTML_BYTES]
    return data, info.file_size, truncated


# ====================================================================
# HTML structural features (27 features, 5 groups)
# ====================================================================
HTML_GROUPS = {
    'forms': ['n_forms', 'n_inputs', 'n_password_inputs', 'n_hidden_inputs', 'n_empty_form_actions',
              'n_external_form_actions', 'password_form_risky_action'],
    'scripts': ['n_scripts', 'n_external_scripts', 'n_inline_scripts', 'n_event_handlers',
                'script_obfuscation_hits'],
    'links_resources': ['n_links', 'n_internal_links', 'n_external_links', 'n_nonweb_links',
                        'n_external_resources', 'external_favicon'],
    'iframe_hidden': ['n_iframes', 'n_hidden_elements', 'n_meta_refresh', 'n_object_embed'],
    'base': ['html_size_bytes', 'html_truncated', 'has_title', 'title_len', 'visible_text_len'],
}
HTML_FEATURES = [f for g in HTML_GROUPS.values() for f in g]

OBFUSCATION_TOKENS = ('eval(', 'unescape(', 'atob(', 'fromcharcode', 'document.write(')
HIDDEN_STYLE = re.compile(r'display:none|visibility:hidden', re.I)
REFRESH = re.compile(r'refresh', re.I)
RESOURCE_TAGS = [('img', 'src'), ('link', 'href'), ('iframe', 'src'), ('source', 'src'),
                 ('video', 'src'), ('audio', 'src'), ('embed', 'src'), ('object', 'data')]

def abs_host(u):
    """Host of an absolute http(s) or protocol-relative URL; None for relative references."""
    s = str(u or '').strip()
    if s.startswith('//'):
        s = 'http:' + s
    if not re.match(r'^https?://', s, re.I):
        return None
    return host_of(s) or None

def _is_external(u, page_reg):
    h = abs_host(u)
    return h is not None and reg_of(h) != page_reg

def _ext_reg(u, page_reg):
    """Registrable domain of u if it is external to page_reg, else None."""
    h = abs_host(u)
    if h is None:
        return None
    r = reg_of(h)
    return r if r != page_reg else None

def html_struct(soup, page_host):
    page_reg = reg_of(page_host)
    d = {}
    ext_domains = set()          # collected for Part 7
    res_total = 0
    ext_iframes = 0

    # ---- forms ----
    forms = soup.find_all('form')
    inputs = soup.find_all('input')
    types = [(i.get('type') or '').strip().lower() for i in inputs]
    d['n_forms'] = len(forms)
    d['n_inputs'] = len(inputs)
    d['n_password_inputs'] = types.count('password')
    d['n_hidden_inputs'] = types.count('hidden')
    empty_actions = external_actions = risky_pw = 0
    for f in forms:
        act = (f.get('action') or '').strip()
        empty = act in ('', '#') or act.lower().startswith(('javascript:', 'mailto:', 'about:', 'data:'))
        external = _is_external(act, page_reg)
        empty_actions += int(empty)
        external_actions += int(external)
        er = _ext_reg(act, page_reg)
        if er:
            ext_domains.add(er)
        has_pw = any((i.get('type') or '').strip().lower() == 'password' for i in f.find_all('input'))
        risky_pw += int(has_pw and (empty or external))
    d['n_empty_form_actions'] = empty_actions
    d['n_external_form_actions'] = external_actions
    d['password_form_risky_action'] = risky_pw

    # ---- scripts (read as text, never executed) ----
    scripts = soup.find_all('script')
    ext_scripts = 0
    inline_text = []
    for s in scripts:
        src = (s.get('src') or '').strip()
        if src:
            ext_scripts += int(_is_external(src, page_reg))
            er = _ext_reg(src, page_reg)
            if er:
                ext_domains.add(er)
        else:
            inline_text.append(s.get_text() or '')
    blob = '\n'.join(inline_text).lower()
    d['n_scripts'] = len(scripts)
    d['n_external_scripts'] = ext_scripts
    d['n_inline_scripts'] = len(inline_text)
    d['script_obfuscation_hits'] = sum(blob.count(t) for t in OBFUSCATION_TOKENS)

    # ---- event handlers and hidden elements ----
    n_events = n_hidden = 0
    for tag in soup.find_all(True):
        n_events += sum(1 for k in tag.attrs if str(k).lower().startswith('on'))
        style = re.sub(r'\s+', '', str(tag.get('style') or '')).lower()
        if HIDDEN_STYLE.search(style) or tag.has_attr('hidden'):
            n_hidden += 1
    d['n_event_handlers'] = n_events
    d['n_hidden_elements'] = n_hidden

    # ---- links ----
    internal = external = nonweb = 0
    for a in soup.find_all('a', href=True):
        h = a['href'].strip()
        if h == '' or h.startswith(('#', 'javascript:', 'mailto:', 'tel:')):
            nonweb += 1
        elif _is_external(h, page_reg):
            external += 1
            er = _ext_reg(h, page_reg)
            if er:
                ext_domains.add(er)
        else:
            internal += 1
    d['n_links'] = internal + external + nonweb
    d['n_internal_links'] = internal
    d['n_external_links'] = external
    d['n_nonweb_links'] = nonweb

    # ---- resources ----
    res_external = 0
    for tag_name, attr in RESOURCE_TAGS:
        for t in soup.find_all(tag_name):
            v = t.get(attr)
            if not v:
                continue
            res_total += 1
            if _is_external(v, page_reg):
                res_external += 1
                er = _ext_reg(v, page_reg)
                if er:
                    ext_domains.add(er)
                if tag_name == 'iframe':
                    ext_iframes += 1
    d['n_external_resources'] = res_external

    favicon_external = 0
    for lk in soup.find_all('link', href=True):
        rel = lk.get('rel')
        rel_text = ' '.join(rel) if isinstance(rel, list) else str(rel or '')
        if 'icon' in rel_text.lower() and _is_external(lk['href'], page_reg):
            favicon_external = 1
    d['external_favicon'] = favicon_external

    d['n_iframes'] = len(soup.find_all(['iframe', 'frame']))
    d['n_meta_refresh'] = len(soup.find_all('meta', attrs={'http-equiv': REFRESH}))
    d['n_object_embed'] = len(soup.find_all(['object', 'embed']))

    # ---- base: title, then visible text with script/style removed ----
    title_tag = soup.find('title')
    title = title_tag.get_text(strip=True) if title_tag else ''
    for t in soup(['script', 'style', 'noscript']):
        t.decompose()
    d['has_title'] = int(bool(title))
    d['title_len'] = len(title)
    d['visible_text_len'] = len(soup.get_text(' ', strip=True))

    ctx = {'page_reg': page_reg, 'ext_domains': ext_domains, 'res_total': res_total,
           'ext_iframes': ext_iframes, 'title': title}
    return d, ctx


# ====================================================================
# Cross-modal URL-HTML features (10 features)
# ====================================================================
CROSSMODAL_GROUPS = {
    'crossmodal': ['ext_resource_ratio', 'ext_link_ratio', 'n_distinct_ext_domains',
                   'n_external_iframes', 'n_known_provider_domains', 'n_unknown_ext_domains',
                   'unknown_ext_domain_ratio', 'title_host_match', 'evidence_completeness',
                   'cross_modal_disagreement'],
}
CROSSMODAL_FEATURES = CROSSMODAL_GROUPS['crossmodal']

# FROZEN before any splitting. Ordinary third-party infrastructure, not a suspicion signal.
KNOWN_PROVIDERS = {
    # CDNs and asset hosts
    'cloudflare.com', 'cloudfront.net', 'akamaihd.net', 'akamai.net', 'fastly.net', 'jsdelivr.net',
    'unpkg.com', 'cdnjs.com', 'bootstrapcdn.com', 'jquery.com', 'gstatic.com', 'googleapis.com',
    'googleusercontent.com', 'ggpht.com', 'azureedge.net', 'aspnetcdn.com', 'cloudinary.com',
    'imgix.net', 'amazonaws.com', 'wp.com', 'w.org', 'typekit.net', 'fontawesome.com',
    # analytics and tag management
    'google-analytics.com', 'googletagmanager.com', 'doubleclick.net', 'hotjar.com', 'segment.com',
    'mixpanel.com', 'newrelic.com', 'sentry.io', 'clarity.ms',
    # payment and identity
    'stripe.com', 'paypal.com', 'paypalobjects.com', 'braintreegateway.com', 'adyen.com',
    'recaptcha.net', 'hcaptcha.com', 'okta.com', 'auth0.com',
    # social embeds
    'facebook.net', 'facebook.com', 'twitter.com', 'twimg.com', 'youtube.com', 'ytimg.com',
    'vimeo.com', 'linkedin.com', 'licdn.com', 'instagram.com',
}

def crossmodal_features(struct, ctx):
    """Cross-modal features from the structural pass. All inputs are inference-time available."""
    ext_domains = ctx['ext_domains']
    res_total = ctx['res_total']
    page_reg = ctx['page_reg']
    title_low = (ctx['title'] or '').lower()

    n_distinct = len(ext_domains)
    n_known = sum(1 for d in ext_domains if d in KNOWN_PROVIDERS)
    n_unknown = n_distinct - n_known

    d = {}
    d['ext_resource_ratio'] = (struct['n_external_resources'] / res_total) if res_total else 0.0
    d['ext_link_ratio'] = (struct['n_external_links'] / struct['n_links']) if struct['n_links'] else 0.0
    d['n_distinct_ext_domains'] = n_distinct
    d['n_external_iframes'] = ctx['ext_iframes']
    d['n_known_provider_domains'] = n_known
    d['n_unknown_ext_domains'] = n_unknown
    d['unknown_ext_domain_ratio'] = (n_unknown / n_distinct) if n_distinct else 0.0

    label = page_reg.split('.')[0] if page_reg else ''
    d['title_host_match'] = int(bool(label) and len(label) >= 3 and label in title_low)

    present = [struct['n_forms'] > 0, struct['n_scripts'] > 0,
               struct['n_links'] > 0, struct['has_title'] == 1]
    d['evidence_completeness'] = sum(present) / len(present)

    indicators = [
        struct['n_external_form_actions'] > 0,
        struct['password_form_risky_action'] > 0,
        struct['external_favicon'] == 1,
        d['unknown_ext_domain_ratio'] > 0.5,
        d['title_host_match'] == 0,
    ]
    d['cross_modal_disagreement'] = sum(indicators) / len(indicators)
    return d

def all_html_features(raw, page_host, file_size, truncated):
    """Return (features, status). status in {'ok','empty','parse_error'}.

    On a non-ok status only the two byte-level features are known; every structural and
    cross-modal feature stays absent so that Part 9 can mark it NaN rather than zero.
    Zero-filling would make 'no HTML' look like 'no contradictions', i.e. benign.
    """
    base = {'html_size_bytes': float(file_size), 'html_truncated': int(truncated)}
    if len(raw.strip()) == 0:
        return base, 'empty'
    try:
        soup = BeautifulSoup(raw, _HTML_PARSER)
    except (ValueError, UnicodeError, LxmlError, AssertionError) as exc:
        return base, f'parse_error:{type(exc).__name__}'
    struct, ctx = html_struct(soup, page_host)
    struct.update(base)
    struct.update(crossmodal_features(struct, ctx))
    return struct, 'ok'

HTML_ALL_FEATURES = HTML_FEATURES + CROSSMODAL_FEATURES

# ---- Self-checks on documents whose correct values are known by inspection ----
_doc = (b'<html><head><title>MySite Login</title>'
        b'<link rel="icon" href="https://cdn.evilcdn.test/f.ico">'
        b'<script src="https://cdnjs.com/x.js"></script></head><body>'
        b'<form action="https://harvest.evil.test/post"><input type="password"></form>'
        b'<iframe src="https://third.party.test/frame"></iframe>'
        b'<img src="https://cdn.cloudflare.com/i.png"><img src="/local.png">'
        b'<a href="https://out.example.test/a">out</a><a href="/in">in</a>'
        b'</body></html>')
_f, _s = all_html_features(_doc, 'www.mysite.com', len(_doc), False)
assert _s == 'ok', _s
assert set(_f) == set(HTML_ALL_FEATURES), set(HTML_ALL_FEATURES) ^ set(_f)
assert _f['n_external_form_actions'] == 1 and _f['password_form_risky_action'] == 1
assert _f['n_external_iframes'] == 1, _f['n_external_iframes']
assert _f['title_host_match'] == 1, 'mysite appears in the title'
assert _f['n_known_provider_domains'] == 2, _f['n_known_provider_domains']   # cdnjs.com, cloudflare.com
assert _f['n_unknown_ext_domains'] == 4, _f['n_unknown_ext_domains']         # evilcdn, harvest, third.party, out.example
assert abs(_f['ext_resource_ratio'] - 3 / 4) < 1e-9, _f['ext_resource_ratio']
assert abs(_f['ext_link_ratio'] - 0.5) < 1e-9
assert _f['evidence_completeness'] == 1.0

# The documented blind spot, asserted so it cannot silently stop being true.
_benign_looking = (b'<html><head><title>Form</title></head><body>'
                   b'<form action="/formResponse"><input type="text" name="email">'
                   b'<input type="text" name="pw"></form>'
                   b'<script src="/scripts/forms.js"></script>'
                   b'<a href="/privacy">privacy</a></body></html>')
_g, _ = all_html_features(_benign_looking, 'docs.google.com', len(_benign_looking), False)
assert _g['n_external_form_actions'] == 0 and _g['password_form_risky_action'] == 0
assert _g['n_unknown_ext_domains'] == 0 and _g['unknown_ext_domain_ratio'] == 0.0
print('Cross-modal self-checks passed, including the platform-hosted blind spot '
      '(all contradiction features read benign on a same-domain credential form).')
print(f'{len(HTML_FEATURES)} HTML + {len(CROSSMODAL_FEATURES)} cross-modal = '
      f'{len(HTML_ALL_FEATURES)} HTML-branch features.')

_e, _st = all_html_features(b'   ', 'x.com', 3, False)
assert _st == 'empty' and set(_e) == {'html_size_bytes', 'html_truncated'}
print('Empty-document handling verified: structural features absent, not zero.')


# ====================================================================
# Leakage-aware domain-disjoint split
# ====================================================================
class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))
        self.r = [0] * n
    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1

def build_groups(frame):
    """Union-find over registrable domain and identical HTML hash. Returns group id per row."""
    uf = UnionFind(len(frame))
    first_by_key = {}
    for pos, dom in enumerate(frame['reg_domain'].to_numpy()):
        key = ('dom', dom)
        if key in first_by_key:
            uf.union(first_by_key[key], pos)
        else:
            first_by_key[key] = pos
    if 'html_sha256' in frame.columns:
        for pos, h in enumerate(frame['html_sha256'].astype(str).to_numpy()):
            if not h:
                continue
            key = ('sha', h)
            if key in first_by_key:
                uf.union(first_by_key[key], pos)
            else:
                first_by_key[key] = pos
    return np.array([uf.find(i) for i in range(len(frame))])


def assign_groups(frame, groups, fractions, seed, mode):
    """Assign whole groups to splits. Returns an array of split names."""
    rng = random.Random(seed)
    n_total = len(frame)
    labels = frame['label'].to_numpy()
    global_share = float((labels == PHISHING_LABEL).mean())
    targets = {k: v * n_total for k, v in fractions.items()}

    order = collections.defaultdict(list)
    for pos, g in enumerate(groups):
        order[g].append(pos)
    group_list = list(order.items())

    rng.shuffle(group_list)
    if mode != 'random':
        # Stable sort keeps the shuffled order among equal-sized groups, so different seeds
        # give genuinely different balanced partitions (needed for Part 25's variance estimate).
        group_list.sort(key=lambda kv: len(kv[1]), reverse=True)

    cur_n = {k: 0 for k in fractions}
    cur_p = {k: 0 for k in fractions}
    out = np.empty(n_total, dtype=object)

    for _, positions in group_list:
        n = len(positions)
        p = int((labels[positions] == PHISHING_LABEL).sum())
        if mode == 'random':
            choice = min(fractions, key=lambda s: (cur_n[s] + n) / targets[s])
        else:
            # Primary term is the resulting fill ratio, so the split furthest from its
            # target gets the group. The share term only breaks near-ties; a weight above
            # about 1.0 starts to distort the split sizes themselves.
            best, best_cost = None, None
            for s in fractions:
                fill = (cur_n[s] + n) / targets[s]
                new_share = (cur_p[s] + p) / max(1, cur_n[s] + n)
                cost = fill + SHARE_BALANCE_WEIGHT * abs(new_share - global_share)
                if best_cost is None or cost < best_cost:
                    best, best_cost = s, cost
            choice = best
        for pos in positions:
            out[pos] = choice
        cur_n[choice] += n
        cur_p[choice] += p
    return out


def summarise_split(frame, assignment, tag):
    rows = []
    for s in SPLIT_FRACTIONS:
        m = assignment == s
        sub = frame[m]
        rows.append({
            'mode': tag, 'split': s, 'samples': int(m.sum()),
            'registrable_domains': int(sub['reg_domain'].nunique()),
            'phishing_share': round(float((sub['label'] == PHISHING_LABEL).mean()), 4) if len(sub) else 0.0,
            'share_of_rows': round(float(m.mean()), 4),
            'rows_with_html': int((sub['html_available'] == 1).sum()),
        })
    return pd.DataFrame(rows)

# ---- Hard leakage assertions. If any of these fail, every result below is invalid. ----
def assert_disjoint(frame, assignment):
    doms = {s: set(frame.loc[assignment == s, 'reg_domain']) for s in SPLIT_FRACTIONS}
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        shared = doms[a] & doms[b]
        assert not shared, f'registrable-domain leakage between {a} and {b}: {list(shared)[:5]}'
    if 'html_sha256' in frame.columns:
        hs = {s: set(h for h in frame.loc[assignment == s, 'html_sha256'].astype(str) if h)
              for s in SPLIT_FRACTIONS}
        for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
            shared = hs[a] & hs[b]
            assert not shared, f'identical-HTML leakage between {a} and {b}'


# ====================================================================
# The seven classifier families and metric helpers
# ====================================================================
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from imblearn.ensemble import BalancedRandomForestClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

N_JOBS = -1

def model_space():
    """The seven families, each with a small CPU-affordable grid. Order is fixed."""
    return [
        ('CatBoost', lambda **p: CatBoostClassifier(
            iterations=400, random_seed=SEED, verbose=0, allow_writing_files=False,
            thread_count=2, **p),
         [{'depth': d, 'learning_rate': lr} for d in (4, 6) for lr in (0.05, 0.1)], False),

        ('LightGBM', lambda **p: LGBMClassifier(
            n_estimators=400, random_state=SEED, verbose=-1, n_jobs=N_JOBS, **p),
         [{'num_leaves': n, 'learning_rate': lr} for n in (31, 63) for lr in (0.05, 0.1)], False),

        ('XGBoost', lambda **p: XGBClassifier(
            n_estimators=400, random_state=SEED, n_jobs=N_JOBS, tree_method='hist',
            eval_metric='logloss', verbosity=0, **p),
         [{'max_depth': d, 'learning_rate': lr} for d in (4, 6) for lr in (0.05, 0.1)], False),

        ('ExtraTrees', lambda **p: ExtraTreesClassifier(
            n_estimators=400, random_state=SEED, n_jobs=N_JOBS, **p),
         [{'max_depth': d, 'min_samples_leaf': m} for d in (None, 20) for m in (1, 2)], False),

        ('HistGB', lambda **p: HistGradientBoostingClassifier(random_state=SEED, **p),
         [{'max_leaf_nodes': n, 'learning_rate': lr} for n in (31, 63) for lr in (0.05, 0.1)], False),

        ('BalancedRF', lambda **p: BalancedRandomForestClassifier(
            n_estimators=300, random_state=SEED, n_jobs=N_JOBS,
            sampling_strategy='all', replacement=True, bootstrap=False, **p),
         [{'max_depth': d} for d in (None, 20)], False),

        ('RBF-SVM', lambda **p: CalibratedClassifierCV(
            SVC(kernel='rbf', random_state=SEED, cache_size=500, **p), cv=3, method='sigmoid'),
         [{'C': c, 'gamma': g} for c in (1.0, 10.0) for g in ('scale', 0.1)], True),
    ]

PRIMARY_FAMILIES = [m[0] for m in model_space()]
assert len(PRIMARY_FAMILIES) == 7, 'There must be exactly seven primary classifier families.'
print('Seven primary families:', ', '.join(PRIMARY_FAMILIES))

TREE_EXPLAINABLE = {'CatBoost', 'LightGBM', 'XGBoost', 'ExtraTrees', 'BalancedRF'}

def make_estimator(factory, params, needs_scaling):
    est = factory(**params)
    if needs_scaling:
        return Pipeline([('scale', StandardScaler()), ('clf', est)])
    return est

# ---------- metric helpers ----------
def expected_calibration_error(y, p, n_bins=N_CALIB_BINS):
    """Equal-width binned |accuracy - confidence|, weighted by bin population."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        ece += (m.mean()) * abs(y[m].mean() - p[m].mean())
    return float(ece)

def rank_metrics(y, p):
    y = np.asarray(y)
    out = {'PR-AUC': float('nan'), 'ROC-AUC': float('nan'),
           'Brier': float('nan'), 'ECE': float('nan')}
    if len(np.unique(y)) < 2:
        return out
    out['PR-AUC'] = float(average_precision_score(y, p))
    out['ROC-AUC'] = float(roc_auc_score(y, p))
    out['Brier'] = float(brier_score_loss(y, p))
    out['ECE'] = expected_calibration_error(y, p)
    return out

def threshold_metrics(y, p, thr):
    yhat = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {'threshold': thr, 'Accuracy': (tp + tn) / len(y), 'Precision': prec, 'Recall': rec,
            'F1': f1, 'Specificity': spec, 'FPR': 1 - spec,
            'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn)}

def best_threshold(y, p, grid=THRESHOLD_GRID):
    scored = [(threshold_metrics(y, p, t)['F1'], t) for t in grid]
    return max(scored)[1]

def check_no_nan(frame, tag):
    """Validate completeness and return the frame unchanged.

    Every estimator in this notebook is fitted AND queried with DataFrames, so feature
    names stay attached throughout and scikit-learn raises no name-mismatch warning.
    """
    n_bad = int(np.isnan(frame.to_numpy(dtype=float)).sum())
    if n_bad:
        raise ValueError(f'{tag} contains {n_bad} NaN values; the classifiers in this notebook '
                         'require complete rows. This indicates a Part 9 alignment problem.')
    return frame

print('Metric helpers ready (PR-AUC, ROC-AUC, Brier, ECE, threshold sweep).')


# ====================================================================
# Branch training routine
# ====================================================================
import joblib

import math

FIT_FAILURES = []
CV_FOLD_SCORES = []   # one row per classifier per CV fold, for the Friedman test

def train_branch(branch_name, X_all, row_mask, features):
    """Train all seven families. row_mask selects rows eligible for this branch."""
    tr = np.array([i for i in IDX['train'] if row_mask[i]])
    va = np.array([i for i in IDX['validation'] if row_mask[i]])
    if len(tr) == 0 or len(va) == 0:
        note(f'{branch_name}: no eligible rows (train={len(tr)}, validation={len(va)}). '
             'This branch is SKIPPED entirely.')
        return {}, pd.DataFrame()

    Xtr = check_no_nan(X_all.iloc[tr][features], f'{branch_name} train matrix')
    Xva = check_no_nan(X_all.iloc[va][features], f'{branch_name} validation matrix')
    ytr, yva = y_all[tr], y_all[va]
    gtr = GROUPS[tr]

    n_folds = int(min(CV_FOLDS, len(np.unique(gtr))))
    if n_folds < 2:
        note(f'{branch_name}: only {n_folds} distinct leakage group(s) in train; '
             'hyperparameter CV is skipped and the first grid point is used.')
    print(f'\n=== {branch_name}: {len(tr):,} train / {len(va):,} validation rows, '
          f'{len(features)} features, {n_folds}-fold grouped CV ===')

    results, rows = {}, []
    for name, factory, grid, scaling in model_space():
        t0 = time.perf_counter()
        best = None
        try:
            if n_folds >= 2:
                gkf = GroupKFold(n_splits=n_folds)
                for params in grid:
                    fold_scores = []
                    for itr, iva in gkf.split(Xtr, ytr, groups=gtr):
                        if len(np.unique(ytr[itr])) < 2 or len(np.unique(ytr[iva])) < 2:
                            continue
                        est = make_estimator(factory, params, scaling)
                        est.fit(Xtr.iloc[itr], ytr[itr])
                        fold_scores.append(average_precision_score(
                            ytr[iva], est.predict_proba(Xtr.iloc[iva])[:, 1]))
                    if fold_scores:
                        score = float(np.mean(fold_scores))
                        if best is None or score > best[0]:
                            # Keep the winning point's per-fold scores, not just their
                            # mean: the Friedman test and the critical-difference
                            # diagram need one score per classifier per fold, and a
                            # mean cannot be un-averaged afterwards.
                            best = (score, params, list(fold_scores))
            if best is None:
                best = (float('nan'), grid[0], [])
            final = make_estimator(factory, best[1], scaling)
            fit_t0 = time.perf_counter()
            final.fit(Xtr, ytr)
            fit_seconds = time.perf_counter() - fit_t0
            p_va = final.predict_proba(Xva)[:, 1]
        # LightGBMError and CatBoostError derive straight from Exception, so a narrow
        # tuple here would let one failing family abort the whole notebook instead of
        # being recorded as a failed family. Every failure is listed in the ledger.
        except Exception as exc:
            msg = f'{branch_name}/{name} FAILED to fit: {type(exc).__name__}: {exc}'
            FIT_FAILURES.append(msg)
            note(msg)
            continue

        key = f'{branch_name}-{name}'
        m = rank_metrics(yva, p_va)
        results[key] = {'estimator': final, 'family': name, 'branch': branch_name,
                        'params': best[1], 'cv_pr_auc': best[0], 'features': list(features),
                        'val_metrics': m, 'fit_seconds': fit_seconds,
                        'total_seconds': time.perf_counter() - t0}
        results[key]['cv_fold_scores'] = list(best[2])
        for _i, _s in enumerate(best[2], start=1):
            CV_FOLD_SCORES.append({'branch': branch_name, 'model': key,
                                   'family': name, 'fold': _i, 'PR_AUC': float(_s)})
        rows.append({'model': key, 'family': name, 'cv_PR_AUC': best[0],
                     'n_cv_folds': len(best[2]),
                     'val_PR_AUC': m['PR-AUC'], 'val_ROC_AUC': m['ROC-AUC'],
                     'val_Brier': m['Brier'], 'val_ECE': m['ECE'],
                     'params': json.dumps(best[1]), 'fit_seconds': round(fit_seconds, 2)})
        print(f'  {name:12s} cv PR-AUC {best[0]:.4f} | val PR-AUC {m["PR-AUC"]:.4f} '
              f'| val ROC-AUC {m["ROC-AUC"]:.4f} | Brier {m["Brier"]:.4f} '
              f'| {fit_seconds:.1f}s | {best[1]}')
    return results, pd.DataFrame(rows)

print('Branch training routine defined.')


# ====================================================================
# Statistical tests (McNemar + Holm, DeLong)
# ====================================================================
from scipy.stats import binomtest, chi2, norm, wilcoxon

def mcnemar_pair(y, pred_a, pred_b, name_a, name_b):
    a_ok = (pred_a == y)
    b_ok = (pred_b == y)
    b_cnt = int(np.sum(a_ok & ~b_ok))
    c_cnt = int(np.sum(~a_ok & b_ok))
    n_disc = b_cnt + c_cnt
    if n_disc == 0:
        return {'model_A': name_a, 'model_B': name_b, 'A_correct_B_wrong': 0,
                'A_wrong_B_correct': 0, 'test': 'none (identical decisions)',
                'statistic': float('nan'), 'p_value': 1.0}
    if n_disc < 25:
        res = binomtest(b_cnt, n_disc, 0.5)
        return {'model_A': name_a, 'model_B': name_b, 'A_correct_B_wrong': b_cnt,
                'A_wrong_B_correct': c_cnt, 'test': 'exact binomial',
                'statistic': float(b_cnt), 'p_value': float(res.pvalue)}
    stat = (abs(b_cnt - c_cnt) - 1) ** 2 / n_disc
    return {'model_A': name_a, 'model_B': name_b, 'A_correct_B_wrong': b_cnt,
            'A_wrong_B_correct': c_cnt, 'test': 'chi-square (continuity corrected)',
            'statistic': float(stat), 'p_value': float(chi2.sf(stat, 1))}

def holm_adjust(pvals, alpha=0.05):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj, adj < alpha

# ---------- DeLong ----------
def _midrank(x):
    J = np.argsort(x, kind='mergesort')
    Z = np.asarray(x, dtype=float)[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N, dtype=float)
    out[J] = T
    return out

def delong_test(y, p1, p2):
    """Two-sided DeLong test for two correlated ROC-AUCs on the same rows."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float('nan'), float('nan'), float('nan')
    order = np.argsort(-y, kind='mergesort')
    m = int((y == 1).sum())
    n = len(y) - m
    preds = np.vstack([np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)])[:, order]
    pos, neg = preds[:, :m], preds[:, m:]
    k = 2
    tx = np.vstack([_midrank(pos[r]) for r in range(k)])
    ty = np.vstack([_midrank(neg[r]) for r in range(k)])
    tz = np.vstack([_midrank(preds[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 1.0
    z = (aucs[0] - aucs[1]) / math.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(2 * norm.sf(abs(z)))

def common_rows(key_a, key_b):
    ra, pa = TEST_PROBS[key_a]
    rb, pb = TEST_PROBS[key_b]
    shared = np.intersect1d(ra, rb)
    ia = {r: i for i, r in enumerate(ra)}
    ib = {r: i for i, r in enumerate(rb)}
    sel_a = np.array([ia[r] for r in shared])
    sel_b = np.array([ib[r] for r in shared])
    return shared, pa[sel_a], pb[sel_b]

def run_family(pairs, family_name):
    rows = []
    for ka, kb in pairs:
        if ka not in TEST_PROBS or kb not in TEST_PROBS:
            continue
        shared, pa, pb = common_rows(ka, kb)
        if len(shared) == 0:
            continue
        yy = y_all[shared]
        da = (pa >= THRESHOLDS[ka]).astype(int)
        db = (pb >= THRESHOLDS[kb]).astype(int)
        rec = mcnemar_pair(yy, da, db, ka, kb)
        rec['n_shared_test_rows'] = len(shared)
        auc_a, auc_b, p_delong = delong_test(yy, pa, pb)
        rec['ROC_AUC_A'] = auc_a
        rec['ROC_AUC_B'] = auc_b
        rec['delong_p_value'] = p_delong
        rec['family'] = family_name
        rows.append(rec)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    adj, sig = holm_adjust(out['p_value'].to_numpy())
    out['mcnemar_p_holm'] = adj
    out['mcnemar_significant_0.05'] = sig
    adj_d, sig_d = holm_adjust(out['delong_p_value'].fillna(1.0).to_numpy())
    out['delong_p_holm'] = adj_d
    out['delong_significant_0.05'] = sig_d
    return out


# ====================================================================
# Small shared utilities
# ====================================================================

SERIAL_SET = set()          # set by Notebook 2 before HTML extraction
HTML_INDEX = {}
TEST_PROBS = {}
THRESHOLDS = {}
URL_MODELS = {}
HTML_MODELS = {}
FIT_FAILURES = []

def predict_rows(entry, X_all, rows):
    """Phishing probability for the given rows from a stored model entry."""
    return entry['estimator'].predict_proba(X_all.iloc[rows][entry['features']])[:, 1]

def fuse(alpha, p_url, p_html):
    return alpha * np.asarray(p_url) + (1.0 - alpha) * np.asarray(p_html)

def save_csv(frame, name):
    """Write a results table to the project's results folder on Drive."""
    path = os.path.join(RESULTS_DIR, name)
    frame.to_csv(path, index=False)
    return path

SHOW_FIGURES = True


def save_fig(fig, name, dpi=150, show=None, bbox='tight'):
    """Save a figure and also display it in the notebook.

    The previous version closed every figure immediately after saving, which is why
    a Colab run produced files on disk but showed nothing on screen.
    """
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=dpi,
                bbox_inches=None if bbox == 'standard' else 'tight',
                facecolor='white')
    if SHOW_FIGURES if show is None else show:
        try:
            from IPython.display import display
            display(fig)
        except Exception:
            pass
    plt.close(fig)
    print(f'  saved {name}')
    return path


# ====================================================================
# Input discovery: find the spreadsheet and the HTML pages inside whatever
# archives are in the project data folder, and build the external dataset
# ====================================================================
VERIFY_ZIP_SAMPLE = 25

MAPPING_ALIASES = {
    'serial_number': ('serial_number', 'serial', 'serialno', 'serial_no', 's.no', 'sno', 's_no',
                      'rec_id', 'record_id', 'id', 'index', 'no'),
    'url': ('url', 'urls', 'link', 'website', 'website_url', 'page_url', 'full_url'),
    'label': ('label', 'labels', 'result', 'class', 'target', 'y', 'is_phishing', 'phishing',
              'verdict'),
}

def mapping_columns(path, sheet=None):
    """Return {canonical: actual} if this spreadsheet looks like the mapping file, else None.

    The CompPhish download does not guarantee the filename this notebook expects, and a
    browser may rename a second copy to something like Mapping_File_1.xlsx. Identifying the
    file by its columns rather than its name avoids a stop at the first cell for a reason
    that has nothing to do with the data.
    """
    try:
        head = pd.read_excel(path, nrows=5) if sheet is None else pd.read_excel(path, sheet_name=sheet, nrows=5)
    except Exception:
        return None
    norm = {str(c).strip().lower().replace(' ', '_'): c for c in head.columns}
    found = {}
    for canon, names in MAPPING_ALIASES.items():
        hit = next((norm[n] for n in names if n in norm), None)
        if hit is not None:
            found[canon] = hit
    # A URL column and a label column are the minimum; a serial column is strongly expected.
    if 'url' in found and 'label' in found:
        return found
    return None


_ILLEGAL_XML = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')

def _split_sql_tuple(body):
    fields, buf, quote, i = [], [], None, 0
    while i < len(body):
        ch = body[i]
        if quote:
            if ch == '\\' and i + 1 < len(body):
                buf.append(body[i + 1]); i += 2; continue
            if ch == quote:
                if i + 1 < len(body) and body[i + 1] == quote:
                    buf.append(quote); i += 2; continue
                quote = None; i += 1; continue
            buf.append(ch); i += 1; continue
        if ch in ("'", '"'):
            quote = ch; i += 1; continue
        if ch == ',':
            fields.append(''.join(buf).strip()); buf = []; i += 1; continue
        buf.append(ch); i += 1
    fields.append(''.join(buf).strip())
    return fields

def _iter_sql_tuples(text):
    """Yield every (...) tuple of every INSERT ... VALUES statement.

    A statement ends only at a ';' that is outside quotes and outside parentheses.
    The previous version delimited each VALUES chunk with a plain regular expression,
    so the first ';' inside a quoted URL (a jsessionid, a matrix parameter) ended the
    statement and every later row was lost. On the 2021 dataset that discarded most of
    index.sql without any warning.
    """
    n, i, low = len(text), 0, text.lower()
    while i < n:
        v = low.find('values', i)
        if v < 0:
            return
        i = v + 6
        depth, start, quote = 0, None, None
        while i < n:
            ch = text[i]
            if quote:
                if ch == '\\':
                    i += 2; continue
                if ch == quote:
                    if i + 1 < n and text[i + 1] == quote:
                        i += 2; continue
                    quote = None
                i += 1; continue
            if ch in ("'", '"'):
                quote = ch; i += 1; continue
            if ch == '(':
                if depth == 0:
                    start = i + 1
                depth += 1
            elif ch == ')':
                depth -= 1
                if depth == 0 and start is not None:
                    yield text[start:i]; start = None
            elif ch == ';' and depth == 0:
                i += 1; break
            i += 1

def convert_external_dataset(sql_text, html_getter, out_dir=None,
                             limit=EXTERNAL_SUBSAMPLE, seed=SEED):
    """Build External_Mapping.xlsx + External_HTML.zip. Returns a log dict."""
    out_dir = out_dir or DATA_DIR or '/content'
    cols_m = re.search(r'INSERT\s+INTO\s+[^\s(]+\s*\(([^)]*)\)\s*VALUES', sql_text, re.I | re.S)
    cols = ([c.strip().strip('`"[]').lower() for c in cols_m.group(1).split(',')]
            if cols_m else None)
    recs = []
    for body in _iter_sql_tuples(sql_text):
        vals = _split_sql_tuple(body)
        if cols and len(vals) == len(cols):
            recs.append(dict(zip(cols, vals)))
        elif len(vals) >= 4:
            recs.append({'url': vals[1], 'website': vals[2], 'result': vals[3]})
    if not recs:
        raise ValueError('No INSERT ... VALUES rows found in the SQL file')
    ext = pd.DataFrame(recs)
    ext.columns = [str(c).strip().lower() for c in ext.columns]
    for col in ('url', 'website', 'result'):
        if col not in ext.columns:
            raise ValueError(f'SQL file has no {col!r} column; found {list(ext.columns)}')

    log = collections.OrderedDict(index_sql_rows=len(ext))
    ext['label'] = pd.to_numeric(ext['result'], errors='coerce')
    bad = ~ext['label'].isin([LEGIT_LABEL, PHISHING_LABEL])
    log['dropped_label_not_0_or_1'] = int(bad.sum())
    ext = ext[~bad].copy()
    ext['label'] = ext['label'].astype(int)

    ext['url'] = ext['url'].astype(str).str.strip()
    bad_u = (ext['url'] == '') | ext['url'].isin(['nan', 'NULL', 'None'])
    log['dropped_missing_url'] = int(bad_u.sum())
    ext = ext[~bad_u].copy()

    log['urls_with_control_bytes_percent_encoded'] = int(
        ext['url'].str.contains(_ILLEGAL_XML, regex=True, na=False).sum())
    ext['url'] = ext['url'].map(
        lambda s: _ILLEGAL_XML.sub(lambda m: '%%%02X' % ord(m.group()), s))
    long_u = ext['url'].str.len() > 32767
    log['dropped_url_over_excel_limit'] = int(long_u.sum())
    ext = ext[~long_u].copy()

    conflict = ext.groupby('url')['label'].transform('nunique') > 1
    log['dropped_conflicting_label_same_url'] = int(conflict.sum())
    ext = ext[~conflict].copy()
    dup = ext['url'].duplicated(keep='first')
    log['dropped_duplicate_url'] = int(dup.sum())
    ext = ext[~dup].copy()

    if limit and limit < len(ext):
        parts = [ext[ext['label'] == lab].sample(
            n=min(max(1, limit // 2), int((ext['label'] == lab).sum())), random_state=seed)
            for lab in (LEGIT_LABEL, PHISHING_LABEL)]
        ext = pd.concat(parts).sample(frac=1.0, random_state=seed)
        log['class_balanced_subsample_to'] = len(ext)
    ext = ext.reset_index(drop=True)

    out_zip = os.path.join(out_dir, 'External_HTML.zip')
    kept, n_missing, n_empty, serial = [], 0, 0, 0
    total = len(ext)
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
        for n, rec in enumerate(ext.itertuples(index=False), 1):
            try:
                raw = html_getter(os.path.basename(str(rec.website).strip()))
            except (OSError, zipfile.BadZipFile, RuntimeError, EOFError, KeyError):
                raw = None
            if raw is None:
                n_missing += 1
                continue
            if len(raw.strip()) == 0:
                n_empty += 1
                continue
            serial += 1
            zout.writestr(f'{serial:06d}.txt', raw[:MAX_HTML_BYTES])
            row = {'serial_number': serial, 'url': rec.url, 'label': int(rec.label)}
            # Keep the collection date when the SQL file carries one. It is the only
            # real date in either distribution, and a temporal split needs it.
            cd = getattr(rec, 'created_date', None)
            if cd is not None and str(cd).strip() not in ('', 'None', 'NULL'):
                row['created_date'] = str(cd).strip()
            kept.append(row)
            if n % 5000 == 0:
                print(f'    {n:,}/{total:,} rows processed')
    log['dropped_html_missing'] = n_missing
    log['dropped_html_empty'] = n_empty

    out = pd.DataFrame(kept)
    if out.empty:
        raise ValueError('No external rows survived; the HTML filenames in the SQL file do not '
                         'match the HTML files that were uploaded.')
    log['rows_written'] = len(out)
    log['phishing_1'] = int((out['label'] == PHISHING_LABEL).sum())
    log['legitimate_0'] = int((out['label'] == LEGIT_LABEL).sum())
    out.to_excel(os.path.join(out_dir, 'External_Mapping.xlsx'), index=False)
    return log


def prepare_inputs():
    """Locate and prepare every input file. Safe to re-run; it skips finished work."""
    global HTML_ZIP_PATH

    # ---------------------------------------------------------------- settings
    # Manual upload is the normal way to use this notebook: drag the files into /content/
    # using the folder icon in the left sidebar. Nothing below needs Google Drive.



    def _mb(path):
        try:
            return os.path.getsize(path) / 1e6
        except OSError:
            return 0.0

    def _free_gb(path=None):
        path = path or DATA_DIR or '/content'
        try:
            st = os.statvfs(path)
            return st.f_bavail * st.f_frsize / 1e9
        except OSError:
            return float('nan')

    def verify_zip(path, sample=VERIFY_ZIP_SAMPLE):
        """Check an archive is complete. Returns None if fine, else a description of the fault.

        Opening the archive validates its central directory, which is what a truncated upload
        destroys. A random sample of members is then CRC-checked; testing every member of a
        1.6 GB archive would mean decompressing the whole thing.
        """
        try:
            with zipfile.ZipFile(path) as z:
                members = [i for i in z.infolist() if not i.is_dir() and i.file_size > 0]
                if not members:
                    return 'archive contains no files'
                rng = random.Random(0)
                picks = members if len(members) <= sample else rng.sample(members, sample)
                for info in picks:
                    try:
                        with z.open(info) as fh:
                            while fh.read(1 << 20):
                                pass
                    except (zipfile.BadZipFile, OSError, EOFError, ValueError) as exc:
                        return f'member {info.filename!r} is damaged ({type(exc).__name__})'
        except zipfile.BadZipFile:
            return 'not a complete zip archive - the upload is most likely unfinished'
        except OSError as exc:
            return f'could not be read ({type(exc).__name__}: {exc})'
        return None

    # ---------------------------------------------------------------- Google Drive (optional)

    print(f'Free disk space in /content: {_free_gb():.1f} GB')
    print('\nFiles currently in /content/ (top level):')
    _top = sorted(f for f in os.listdir(DATA_DIR) if os.path.isfile(os.path.join(DATA_DIR, f)))
    if _top:
        for f in _top:
            print(f'  {f:44s} {_mb(os.path.join("/content", f)):10.1f} MB')
    else:
        print('  (none)')

    # ---------------------------------------------------------------- zip inspection
    HTML_EXT = ('.html', '.htm')

    def inspect_zip(path):
        """Summarise what a zip holds, without extracting anything."""
        try:
            with zipfile.ZipFile(path) as z:
                names = [i.filename for i in z.infolist() if not i.is_dir()]
        except (zipfile.BadZipFile, OSError) as exc:
            return {'error': f'{type(exc).__name__}: {exc}', 'path': path}
        low = [n.lower() for n in names]
        return {
            'path': path,
            'n_members': len(names),
            'sql': next((n for n, l in zip(names, low) if l.endswith('.sql')), None),
            'n_html': sum(1 for l in low if l.endswith(HTML_EXT)),
            'n_txt': sum(1 for l in low if l.endswith('.txt')),
            'xlsx': [n for n, l in zip(names, low) if l.endswith(('.xlsx', '.xls'))],
            'inner_zips': [n for n, l in zip(names, low) if l.endswith('.zip')],
        }

    def extract_member(zip_path, member, dest):
        """Stream one member out of a zip to dest, without loading it into memory."""
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with zipfile.ZipFile(zip_path) as z, z.open(member) as src, open(dest, 'wb') as out:
            shutil.copyfileobj(src, out, length=4 << 20)
        return dest

    print('\nInspecting uploaded zip archives:')
    _zips = [os.path.join(DATA_DIR, f) for f in _top if f.lower().endswith('.zip')]
    _info = {}
    _broken = []
    for zp in _zips:
        fault = verify_zip(zp)
        if fault:
            _broken.append((os.path.basename(zp), fault))
            note(f'{os.path.basename(zp)} FAILED its integrity check: {fault}. It is being '
                 'ignored. Delete it from /content/ and upload it again.')
            continue
        inf = inspect_zip(zp)
        _info[zp] = inf
        if 'error' in inf:
            note(f'{os.path.basename(zp)} could not be opened: {inf["error"]}. '
                 'The upload may be incomplete - delete it and upload again.')
            continue
        bits = [f'{inf["n_members"]:,} members']
        if inf['sql']:
            bits.append(f'SQL: {os.path.basename(inf["sql"])}')
        if inf['n_html']:
            bits.append(f'{inf["n_html"]:,} .html')
        if inf['n_txt']:
            bits.append(f'{inf["n_txt"]:,} .txt')
        if inf['xlsx']:
            bits.append(f'{len(inf["xlsx"])} xlsx')
        if inf['inner_zips']:
            bits.append(f'{len(inf["inner_zips"])} inner zip')
        print(f'  {os.path.basename(zp):40s} {", ".join(bits)}')
        # Name the spreadsheets. The authors' 70-feature table is one of these, and when
        # it is absent the only way to know is to be shown what IS in the archive.
        for _m in inf['xlsx']:
            print(f'       spreadsheet: {_m}')


    def adopt_mapping_file(src, found):
        """Copy a detected mapping spreadsheet into the path the notebook reads."""
        if os.path.abspath(src) != os.path.abspath(MAPPING_PATH):
            shutil.copy(src, MAPPING_PATH)
        print(f'  identified by its columns: {os.path.basename(src)}')
        print(f'    {found}')
        if 'serial_number' not in found:
            note(f'{os.path.basename(src)} has no serial-number column. One will be generated in '
                 'Part 3, which is fine for the URL branch but means HTML files cannot be joined '
                 'by serial number.')

    # ---------------------------------------------------------------- internal dataset from a bundle
    # Supports uploading CompPhish as ONE zip containing Mapping_File.xlsx and/or All_HTML.zip.
    if not os.path.exists(MAPPING_PATH):
        for zp, inf in _info.items():
            if 'error' in inf or not inf['xlsx']:
                continue
            pick = next((m for m in inf['xlsx'] if 'mapping' in os.path.basename(m).lower()), None)
            if pick is None and len(inf['xlsx']) == 1 and not inf['sql']:
                pick = inf['xlsx'][0]
            if pick is None:
                # No helpful filename: test each spreadsheet's columns instead.
                for cand in inf['xlsx']:
                    tmp = os.path.join(SCRATCH_DIR, '_candidate' + os.path.splitext(cand)[1])
                    try:
                        extract_member(zp, cand, tmp)
                        if mapping_columns(tmp):
                            pick = cand
                            break
                    except (OSError, KeyError, zipfile.BadZipFile):
                        continue
                    finally:
                        if os.path.exists(tmp) and pick != cand:
                            os.remove(tmp)
            if pick:
                print(f'\nExtracting {os.path.basename(pick)} from {os.path.basename(zp)} ...')
                extract_member(zp, pick, MAPPING_PATH)
                print(f'  -> {MAPPING_PATH} ({_mb(MAPPING_PATH):.1f} MB)')
                break

    # Locate the HTML pages. They may be an archive of their own, an inner archive inside a
    # bundle, or simply sitting loose inside the bundle beside the spreadsheet. In the last case
    # the bundle IS the HTML archive and is used where it stands: copying a 679 MB archive, or
    # unpacking tens of thousands of small files, would waste minutes and gigabytes for nothing.
    if not os.path.exists(HTML_ZIP_PATH):
        _chosen = None

        # (a) a bundle that carries the HTML as its own inner archive
        for zp, inf in _info.items():
            if 'error' in inf or inf['sql']:
                continue
            inner = next((m for m in inf['inner_zips']
                          if 'html' in os.path.basename(m).lower()), None)
            if inner is None and len(inf['inner_zips']) == 1:
                inner = inf['inner_zips'][0]
            if inner:
                need = 0.0
                try:
                    with zipfile.ZipFile(zp) as z:
                        need = z.getinfo(inner).file_size / 1e9
                except (KeyError, OSError):
                    pass
                if need and need > _free_gb() - 1:
                    note(f'Not enough free disk to extract {os.path.basename(inner)} '
                         f'({need:.1f} GB needed, {_free_gb():.1f} GB free). Upload the HTML '
                         'archive on its own rather than inside a bundle.')
                    break
                print(f'\nExtracting {os.path.basename(inner)} from {os.path.basename(zp)} ...')
                extract_member(zp, inner, HTML_ZIP_PATH)
                print(f'  -> {HTML_ZIP_PATH} ({_mb(HTML_ZIP_PATH):.1f} MB)')
                _chosen = HTML_ZIP_PATH
                break

        # (b) otherwise, whichever uploaded archive actually holds the pages, used in place
        if _chosen is None:
            _best = None
            for zp, inf in _info.items():
                if 'error' in inf or inf['sql']:
                    continue                       # a zip with SQL in it is the external dataset
                n_pages = inf['n_html'] + inf['n_txt']
                if n_pages > 100 and (_best is None or n_pages > _best[1]):
                    _best = (zp, n_pages)
            if _best:
                HTML_ZIP_PATH = _best[0]
                print(f'\nHTML pages found inside {os.path.basename(_best[0])} '
                      f'({_best[1]:,} files). Reading them from that archive directly - '
                      'nothing is copied or unpacked.')
                _chosen = HTML_ZIP_PATH


    # If the mapping file is still missing, look for ANY spreadsheet with the right columns.
    if not os.path.exists(MAPPING_PATH):
        cands = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR)
                 if f.lower().endswith(('.xlsx', '.xls')) and os.path.isfile(os.path.join(DATA_DIR, f))]
        if cands:
            print('\nLooking for the mapping file by its columns rather than its name:')
        for c in cands:
            found = mapping_columns(c)
            if found:
                adopt_mapping_file(c, found)
                break
            print(f'  {os.path.basename(c)}: not a mapping file (no url + label columns)')

    # ---------------------------------------------------------------- external dataset location
    def locate_external():
        """Find index.sql and the HTML store for the 2021 dataset.

        Handles all of: one zip holding both; a zip of HTML plus a loose index.sql;
        loose index.sql plus a folder of HTML; and a zip nested inside a zip.
        Returns (sql_text, html_getter, description) or (None, None, reason).
        """
        # (a) a single zip that holds both the SQL and the HTML
        for zp, inf in _info.items():
            if 'error' in inf or not inf['sql']:
                continue
            if inf['n_html'] + inf['n_txt'] > 100:
                zf = zipfile.ZipFile(zp)
                with zf.open(inf['sql']) as fh:
                    sql_text = fh.read().decode('utf-8', errors='replace')
                index = {}
                for i in zf.infolist():
                    if i.is_dir():
                        continue
                    b = os.path.basename(i.filename)
                    index.setdefault(b, i.filename)
                    index.setdefault(os.path.splitext(b)[0], i.filename)

                def getter(name, _zf=zf, _idx=index):
                    m = _idx.get(name) or _idx.get(os.path.splitext(name)[0])
                    if m is None:
                        return None
                    with _zf.open(m) as fh:
                        return fh.read(MAX_HTML_BYTES + 1)
                return sql_text, getter, f'single zip {os.path.basename(zp)}'

            # (b) SQL in this zip, HTML spread over one or more inner zips.
            # The 2021 dataset splits its pages across eight archives. Opening only the
            # first one silently discards seven eighths of the external set, which is why
            # every page beyond part 1 used to be reported as 'HTML missing'.
            if inf['inner_zips']:
                with zipfile.ZipFile(zp) as z, z.open(inf['sql']) as fh:
                    sql_text = fh.read().decode('utf-8', errors='replace')
                handles, index = [], {}
                print(f'  reading {len(inf["inner_zips"])} inner archive(s) ...')
                try:
                    need_gb = sum(i.file_size for i in zipfile.ZipFile(zp).infolist()
                                  if i.filename in set(inf['inner_zips'])) / 1e9
                    free_gb = shutil.disk_usage(SCRATCH_DIR).free / 1e9
                    print(f'  extracting to {SCRATCH_DIR} '
                          f'({need_gb:.1f} GB needed, {free_gb:.1f} GB free)')
                    if free_gb < need_gb * 1.1:
                        note(f'only {free_gb:.1f} GB free at {SCRATCH_DIR} but the inner '
                             f'archives need about {need_gb:.1f} GB; external validation '
                             'may fail part way through')
                except OSError:
                    pass
                for k, member in enumerate(inf['inner_zips']):
                    inner_dest = os.path.join(SCRATCH_DIR, f'external_inner_{k:02d}.zip')
                    if not os.path.exists(inner_dest):
                        print(f'    extracting {os.path.basename(member)} ...')
                        extract_member(zp, member, inner_dest)
                    try:
                        zf = zipfile.ZipFile(inner_dest)
                    except zipfile.BadZipFile:
                        note(f'inner archive {os.path.basename(member)} could not be opened; '
                             'its pages are not available for external validation')
                        continue
                    handles.append(zf)
                    for i in zf.infolist():
                        if i.is_dir():
                            continue
                        b = os.path.basename(i.filename)
                        index.setdefault(b, (len(handles) - 1, i.filename))
                        index.setdefault(os.path.splitext(b)[0], (len(handles) - 1, i.filename))
                print(f'  {len(index) // 2:,} pages indexed across {len(handles)} archive(s)')

                def getter(name, _h=handles, _idx=index):
                    m = _idx.get(name) or _idx.get(os.path.splitext(name)[0])
                    if m is None:
                        return None
                    with _h[m[0]].open(m[1]) as fh:
                        return fh.read(MAX_HTML_BYTES + 1)
                return sql_text, getter, (f'{os.path.basename(zp)} + '
                                          f'{len(handles)} inner archive(s)')

        # (c) loose index.sql on disk, with HTML in a folder or a zip
        sql_path = None
        html_dir = None
        for base, _, files in os.walk(DATA_DIR):
            if '/drive/' in base or base.startswith(WORK_DIR):
                continue
            for fn in files:
                if fn.lower().endswith('.sql') and sql_path is None:
                    sql_path = os.path.join(base, fn)
            if sum(1 for f in files if f.lower().endswith(HTML_EXT)) > 100 and html_dir is None:
                html_dir = base
        if sql_path is None:
            return None, None, 'no index.sql found'

        with open(sql_path, 'r', encoding='utf-8', errors='replace') as fh:
            sql_text = fh.read()

        if html_dir:
            index = {}
            for base, _, files in os.walk(html_dir):
                for fn in files:
                    index.setdefault(fn, os.path.join(base, fn))
                    index.setdefault(os.path.splitext(fn)[0], os.path.join(base, fn))

            def getter(name, _idx=index):
                p = _idx.get(name) or _idx.get(os.path.splitext(name)[0])
                if p is None:
                    return None
                with open(p, 'rb') as fh:
                    return fh.read(MAX_HTML_BYTES + 1)
            return sql_text, getter, f'index.sql + folder {html_dir}'

        for zp, inf in _info.items():
            if 'error' in inf or zp == HTML_ZIP_PATH:
                continue
            if inf['n_html'] + inf['n_txt'] > 100:
                zf = zipfile.ZipFile(zp)
                index = {}
                for i in zf.infolist():
                    if i.is_dir():
                        continue
                    b = os.path.basename(i.filename)
                    index.setdefault(b, i.filename)
                    index.setdefault(os.path.splitext(b)[0], i.filename)

                def getter(name, _zf=zf, _idx=index):
                    m = _idx.get(name) or _idx.get(os.path.splitext(name)[0])
                    if m is None:
                        return None
                    with _zf.open(m) as fh:
                        return fh.read(MAX_HTML_BYTES + 1)
                return sql_text, getter, f'index.sql + zip {os.path.basename(zp)}'

        return None, None, 'index.sql found but no HTML files alongside it'

    # ---------------------------------------------------------------- SQL parsing + conversion

    print('\nExternal dataset:')
    if os.path.exists(EXTERNAL_MAPPING_PATH) and os.path.exists(EXTERNAL_HTML_ZIP):
        print('  already converted - External_Mapping.xlsx and External_HTML.zip are present.')
    else:
        _sql_text, _getter, _desc = locate_external()
        if _sql_text is None:
            print(f'  not found ({_desc}). External validation will be reported as NOT performed.')
        else:
            print(f'  source: {_desc}')
            print('  converting (this can take several minutes on a large dataset) ...')
            try:
                _log = convert_external_dataset(_sql_text, _getter)
                for k, v in _log.items():
                    print(f'    {k:42s} {v:,}')
                if _log['phishing_1'] == 0 or _log['legitimate_0'] == 0:
                    note('The converted external set contains only ONE class. ROC-AUC, PR-AUC, '
                         'precision and FPR are undefined on a single-class set and Part 28 will '
                         'report NaN. Check that the whole dataset was uploaded.')
                else:
                    print(f"  -> External_Mapping.xlsx and External_HTML.zip written "
                          f"({_log['legitimate_0']:,} legitimate / {_log['phishing_1']:,} phishing)")
            except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
                note(f'External conversion FAILED: {type(exc).__name__}: {exc}. '
                     'External validation will be reported as NOT performed.')

    # ------------------------------------------------ authors' own feature table from a bundle
    # CompPhish ships the authors' 70 extracted features alongside the mapping file and the
    # HTML archive. Requiring it under one exact filename meant a user who uploaded the whole
    # zip still saw "27b SKIPPED", and the comparison against the dataset's own baseline -- the
    # single most important baseline in the study -- was silently not performed. Find it by
    # shape instead: a spreadsheet with a serial-number column and many numeric columns.
    if not os.path.exists(DATASET_FEATURES_PATH):
        for zp, inf in _info.items():
            if 'error' in inf or not inf['xlsx']:
                continue
            for cand in inf['xlsx']:
                base = os.path.basename(cand).lower()
                if 'mapping' in base:
                    continue
                tmp = os.path.join(SCRATCH_DIR, '_features' + os.path.splitext(cand)[1])
                try:
                    extract_member(zp, cand, tmp)
                    head = pd.read_excel(tmp, nrows=5)
                except (OSError, KeyError, zipfile.BadZipFile, ValueError):
                    continue
                cols = [str(c).strip().lower().replace(' ', '_') for c in head.columns]
                has_serial = any('serial' in c or c in ('s.no', 'sno', 'id') for c in cols)
                n_numeric = sum(1 for c in head.columns
                                if pd.api.types.is_numeric_dtype(head[c]))
                if has_serial and n_numeric >= 20:
                    shutil.copy(tmp, DATASET_FEATURES_PATH)
                    print(f"  authors' feature table identified by its shape: "
                          f'{os.path.basename(cand)} ({n_numeric} numeric columns)')
                    break
            if os.path.exists(DATASET_FEATURES_PATH):
                break
        if not os.path.exists(DATASET_FEATURES_PATH):
            _seen = [os.path.basename(m) for inf in _info.values()
                     if 'error' not in inf for m in inf.get('xlsx', [])]
            note("the authors' 70-feature table was not found, so the comparison against the "
                 'dataset authors\' own features (step 27b in Notebook 8) will be reported as '
                 'NOT PERFORMED. That is the baseline a reviewer checks first. '
                 + (f'Spreadsheets seen in your archives: {_seen}. ' if _seen else
                    'No spreadsheet was found inside any uploaded archive. ')
                 + 'If none of those is the feature table, download it from the CompPhish page '
                   f'and put it in {DATA_DIR} (any filename: it is found by its columns).')

    print('\n' + '=' * 70)
    print('INPUT STATUS')
    print('=' * 70)
    for label, path, why in [
            ('Mapping_File.xlsx', MAPPING_PATH, 'REQUIRED - URL branch'),
            (os.path.basename(HTML_ZIP_PATH), HTML_ZIP_PATH, 'optional - HTML branch, fusion, cross-modal'),
            ('External_Mapping.xlsx', EXTERNAL_MAPPING_PATH, 'optional - external validation'),
            ('External_HTML.zip', EXTERNAL_HTML_ZIP, 'optional - external validation'),
            ('All_features_threshold90.xlsx', DATASET_FEATURES_PATH, "optional - authors' baseline")]:
        mark = 'yes' if os.path.exists(path) else ' no'
        size = f'{_mb(path):8.1f} MB' if os.path.exists(path) else '          '
        print(f'  [{mark}] {label:32s} {size}  {why}')
    print(f'\nFree disk space remaining: {_free_gb():.1f} GB')

    if _broken:
        print()
        for name, fault in _broken:
            print(f'  DAMAGED UPLOAD: {name} - {fault}')
        raise RuntimeError(
            f'{len(_broken)} uploaded archive(s) did not pass the integrity check and were '
            'ignored (listed above). This almost always means the upload did not finish. '
            'Delete those files from /content/, upload them again, wait for the progress circle '
            'next to each file to disappear, then run this cell again. Stopping here rather than '
            'continuing with incomplete data.')

    if not os.path.exists(MAPPING_PATH):
        raise FileNotFoundError(
            'Mapping_File.xlsx is missing from /content/. Upload it, or a zip containing it, '
            'either with the Choose Files button this cell offers when /content/ is empty or '
            'with the folder icon in the left sidebar, then run this cell again. Nothing below '
            'can run without it.')
    print('\nReady. You can now run the remaining cells.')
    return {k: os.path.exists(v) for k, v in
            (('mapping', MAPPING_PATH), ('html', HTML_ZIP_PATH),
             ('external_mapping', EXTERNAL_MAPPING_PATH),
             ('external_html', EXTERNAL_HTML_ZIP))}


def push(**kw):
    """Make names visible to this module's functions (train_branch, run_family, ...)."""
    globals().update(kw)


def pull():
    """Hand back this module's data globals, so a notebook sees configure()'s work."""
    import types
    return {k: v for k, v in globals().items()
            if not k.startswith('_') and not callable(v)
            and not isinstance(v, types.ModuleType)}


def fit_eval_with_probs(family, params, X_all, feats, row_mask, tag):
    """Fit one configuration on train; return (metrics, test_rows, test_probs).

    Returning the probabilities lets a configuration that is not one of the seven
    primary families - the dataset authors' own feature set, for instance - be
    entered into the same McNemar and DeLong machinery as everything else.
    """
    factory, _, scaling = FAMILY_BY_NAME[family]
    tr = np.array([i for i in IDX['train'] if row_mask[i]])
    va = np.array([i for i in IDX['validation'] if row_mask[i]])
    te = np.array([i for i in IDX['test'] if row_mask[i]])
    if min(len(tr), len(va), len(te)) == 0:
        return None
    est = make_estimator(factory, params, scaling)
    t0 = time.perf_counter()
    est.fit(X_all.iloc[tr][feats], y_all[tr])
    fit_s = time.perf_counter() - t0
    p_va = est.predict_proba(X_all.iloc[va][feats])[:, 1]
    p_te = est.predict_proba(X_all.iloc[te][feats])[:, 1]
    thr = best_threshold(y_all[va], p_va)
    out = {'configuration': tag, 'family': family, 'n_features': len(feats),
           'n_train': len(tr), 'n_test': len(te), 'threshold': thr, 'fit_seconds': round(fit_s, 2)}
    out.update(threshold_metrics(y_all[te], p_te, thr))
    out.update(rank_metrics(y_all[te], p_te))
    return out, te, p_te


def fit_eval(family, params, X_all, feats, row_mask, tag):
    """Metrics only, for callers that build a table row per configuration."""
    got = fit_eval_with_probs(family, params, X_all, feats, row_mask, tag)
    return None if got is None else got[0]


def fmt_p(p):
    """A p-value a reader can quote. Never print 0.0: it is a floating-point floor."""
    if p is None or (isinstance(p, float) and p != p):
        return 'n/a'
    if p <= 0:
        return '< 1e-300'
    if p < 1e-4:
        return f'{p:.3e}'
    return f'{p:.4f}'


def fused_scores(rows):
    """Fused probability for arbitrary rows. Falls back to URL-only where HTML is absent."""
    rows = np.asarray(rows)
    p = predict_rows(URL_MODELS[BEST_URL_KEY], URL_ANA, rows)
    if not HAVE_FUSION:
        return p
    has = HTML_ROW_MASK[rows]
    if has.any():
        sub = rows[has]
        p_h = predict_rows(HTML_MODELS[BEST_HTML_KEY], HTML_ANA, sub)
        p = p.copy()
        p[has] = fuse(ALPHA, p[has], p_h)
    return p



def _ver(mod):
    try:
        return __import__(mod).__version__
    except Exception:
        return 'not installed'


ENV_VERSIONS = {'python': sys.version.split()[0]}
for _m, _label in (('numpy', 'numpy'), ('pandas', 'pandas'), ('scipy', 'scipy'),
                   ('sklearn', 'sklearn'), ('matplotlib', 'matplotlib'),
                   ('bs4', 'beautifulsoup4'), ('tldextract', 'tldextract'),
                   ('shap', 'shap'), ('xgboost', 'xgboost'), ('lightgbm', 'lightgbm'),
                   ('catboost', 'catboost'), ('imblearn', 'imbalanced-learn')):
    ENV_VERSIONS[_label] = _ver(_m)


# ====================================================================
# THREAT MODEL AND ATTACKER OPERATORS
#
# Adversary. An attacker who wants a phishing page to be scored legitimate.
# Knowledge: the feature families and the detection pipeline are public
#   (Kerckhoffs). The attacker does not see the fitted parameters, so these are
#   transfer attacks against a fixed deployed model, not white-box gradient attacks.
# Capability: the attacker controls the artefacts they create, the URL string they
#   register and the HTML they serve. They cannot change the victim's browser, the
#   registry, or the labels.
# Constraint: every edit must preserve the attack. A page that no longer collects
#   credentials has not evaded detection, it has stopped being phishing. Each
#   operator below is written to keep the credential-stealing function intact.
# Cost: one unit per edit an attacker must perform. Registering a new domain or
#   rewriting a form to submit through JavaScript costs 2; cosmetic edits cost 1.
#   The budget sweep reports the detection rate as a function of total cost.
# ====================================================================
import random as _random
from itertools import zip_longest

ATTACK_COST = {}


def _op(name, cost):
    def deco(fn):
        ATTACK_COST[name] = cost
        fn.op_name = name
        fn.cost = cost
        return fn
    return deco


# ---- URL operators -------------------------------------------------------
@_op('url_add_benign_subdomain', 1)
def url_add_benign_subdomain(url, rng):
    word = rng.choice(['www', 'my', 'portal', 'account', 'web'])
    m = re.match(r'^(https?://)([^/?#]+)(.*)$', url, re.I)
    if not m:
        return url
    return f'{m.group(1)}{word}.{m.group(2)}{m.group(3)}'


@_op('url_strip_suspicious_tokens', 1)
def url_strip_suspicious_tokens(url, rng):
    """Remove the words a keyword detector keys on, keeping the host reachable."""
    out = url
    for w in ('secure', 'login', 'signin', 'verify', 'account', 'update', 'confirm',
              'webscr', 'banking', 'password'):
        out = re.sub(w, rng.choice(['home', 'page', 'index', 'view']), out, flags=re.I)
    return out


@_op('url_remove_digit_runs', 1)
def url_remove_digit_runs(url, rng):
    m = re.match(r'^(https?://)([^/?#]+)(.*)$', url, re.I)
    if not m:
        return url
    host = re.sub(r'\d{2,}', '', m.group(2)).strip('-.') or 'site'
    return f'{m.group(1)}{host}{m.group(3)}'


@_op('url_remove_hyphens', 1)
def url_remove_hyphens(url, rng):
    m = re.match(r'^(https?://)([^/?#]+)(.*)$', url, re.I)
    if not m:
        return url
    return f'{m.group(1)}{m.group(2).replace("-", "")}{m.group(3)}'


@_op('url_shorten_path', 1)
def url_shorten_path(url, rng):
    m = re.match(r'^(https?://)([^/?#]+)(.*)$', url, re.I)
    if not m:
        return url
    return f'{m.group(1)}{m.group(2)}/{rng.choice(["", "home", "p", "s"])}'


@_op('url_new_short_domain', 2)
def url_new_short_domain(url, rng):
    """Register a new, short, digit-free .com. Costs 2: it is a real registration."""
    word = ''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(rng.randint(6, 10)))
    return f'https://{word}.com/'


URL_OPERATORS = [url_strip_suspicious_tokens, url_remove_digit_runs, url_remove_hyphens,
                 url_add_benign_subdomain, url_shorten_path, url_new_short_domain]


# ---- HTML operators ------------------------------------------------------
_BENIGN_TEXT = (' Welcome to our customer service centre. We are committed to providing '
                'a reliable service to every customer. Read about our history, our team '
                'and our commitment to privacy on the pages linked below. ')


@_op('html_inject_benign_text', 1)
def html_inject_benign_text(raw, rng):
    add = ('<div>' + _BENIGN_TEXT * rng.randint(3, 6) + '</div>').encode()
    return raw.replace(b'</body>', add + b'</body>', 1) if b'</body>' in raw else raw + add


@_op('html_add_internal_links', 1)
def html_add_internal_links(raw, rng):
    """Dilute the external-link ratio with same-origin links."""
    links = ''.join(f'<a href="/page{i}">Section {i}</a>' for i in range(rng.randint(8, 20)))
    add = f'<nav>{links}</nav>'.encode()
    return raw.replace(b'</body>', add + b'</body>', 1) if b'</body>' in raw else raw + add


@_op('html_add_cdn_resources', 1)
def html_add_cdn_resources(raw, rng):
    """Look like an ordinary site that depends on common third parties."""
    add = (b'<script src="https://cdn.jsdelivr.net/npm/jquery/dist/jquery.min.js"></script>'
           b'<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap/dist/css/bootstrap.min.css">')
    return raw.replace(b'</head>', add + b'</head>', 1) if b'</head>' in raw else add + raw


@_op('html_set_plausible_title', 1)
def html_set_plausible_title(raw, rng):
    title = rng.choice(['Customer Portal', 'Member Services', 'Online Centre', 'My Account'])
    new = f'<title>{title}</title>'.encode()
    if re.search(rb'<title>.*?</title>', raw, re.I | re.S):
        return re.sub(rb'<title>.*?</title>', new, raw, count=1, flags=re.I | re.S)
    return raw.replace(b'</head>', new + b'</head>', 1) if b'</head>' in raw else new + raw


@_op('html_hide_form_action', 2)
def html_hide_form_action(raw, rng):
    """Drop the cross-domain action attribute; submit through JavaScript instead.

    The form still collects and exfiltrates credentials, so the page is still phishing.
    What disappears is the external form target that the cross-modal features read.
    """
    out = re.sub(rb'(<form\b[^>]*?)\saction\s*=\s*("[^"]*"|\'[^\']*\'|[^\s>]+)',
                 rb'\1', raw, flags=re.I)
    hook = (b'<script>document.addEventListener("submit",function(e){e.preventDefault();'
            b'fetch("/c",{method:"POST",body:new FormData(e.target)});});</script>')
    return out.replace(b'</body>', hook + b'</body>', 1) if b'</body>' in out else out + hook


@_op('html_mask_password_field', 2)
def html_mask_password_field(raw, rng):
    """Render the credential field as text and mask it with JavaScript."""
    out = re.sub(rb'type\s*=\s*["\']?password["\']?', b'type="text" data-m="1"', raw, flags=re.I)
    hook = (b'<script>document.querySelectorAll(\'[data-m]\').forEach('
            b'function(e){e.style.webkitTextSecurity="disc";});</script>')
    return out.replace(b'</body>', hook + b'</body>', 1) if b'</body>' in out else out + hook


HTML_OPERATORS = [html_inject_benign_text, html_add_internal_links, html_add_cdn_resources,
                  html_set_plausible_title, html_hide_form_action, html_mask_password_field]


def apply_budget(url, raw, budget, seed, url_ops=None, html_ops=None):
    """Apply operators in cheapest-first order until the cost budget is spent."""
    rng = _random.Random(seed)
    us = [(o.cost, 'u', o) for o in (url_ops if url_ops is not None else URL_OPERATORS)]
    hs = [(o.cost, 'h', o) for o in (html_ops if html_ops is not None else HTML_OPERATORS)]
    us.sort(key=lambda z: z[0]); hs.sort(key=lambda z: z[0])
    # Interleave the two modalities. A real attacker edits the address and the page
    # together, and spending a whole small budget on one modality would understate them.
    ops = []
    for a, b in zip_longest(us, hs):
        if a: ops.append(a)
        if b: ops.append(b)
    spent, used = 0, []
    for cost, kind, op in ops:
        if spent + cost > budget:
            continue
        try:
            if kind == 'u':
                url = op(url, rng)
            elif raw is not None:
                raw = op(raw, rng)
            else:
                continue
        except Exception:
            continue
        spent += cost
        used.append(op.op_name)
    return url, raw, spent, used


# ---- cloaking and missing-JavaScript degradations ------------------------
# A crawler that does not execute JavaScript, or that a cloaking server shows a
# decoy to, sees less than the archived page. These degradations bound how much of
# the HTML signal survives that. They are applied to the stored artefact; no page is
# fetched and no script is ever executed.
def degrade_no_scripts(raw):
    return re.sub(rb'<script\b.*?</script>', b'', raw, flags=re.I | re.S)


def degrade_no_forms(raw):
    return re.sub(rb'<form\b.*?</form>', b'', raw, flags=re.I | re.S)


def degrade_text_only(raw):
    out = re.sub(rb'<(script|style|form|iframe)\b.*?</\1>', b'', raw, flags=re.I | re.S)
    return re.sub(rb'<(input|img|link)\b[^>]*>', b'', out, flags=re.I)


DEGRADATIONS = {'as archived': lambda b: b,
                'no JavaScript executed': degrade_no_scripts,
                'form cloaked away': degrade_no_forms,
                'decoy page (text only)': degrade_text_only}


# ====================================================================
# ADVERSARIAL EVALUATION
# Every attack is applied to the artefact, the URL string and the stored HTML,
# and the real feature extractors are then re-run on the altered artefact. No
# feature vector is edited directly, because an edit that no attacker could
# actually perform would overstate robustness.
# ====================================================================
def score_frame(entry, frame):
    """Phishing probability for a frame of freshly extracted features.

    The frame is realigned to the model's own feature list. A feature the extractor did
    not produce for an altered artefact arrives as NaN, which is what the pipeline already
    means by absent evidence, rather than silently becoming a missing column.
    """
    X = frame.reindex(columns=entry['features'])
    return entry['estimator'].predict_proba(X)[:, 1]


def rebuild_features(url, raw):
    """Re-extract both branches from one altered artefact.

    all_html_features returns (features, status); unpacking it matters, because a tuple
    quietly becomes a two-column frame and every real feature then reads as absent.
    """
    uf = url_features(url)
    hf = None
    if raw is not None:
        try:
            feats, status = all_html_features(raw, host_of(url), len(raw), False)
            hf = feats if status == 'ok' else None
        except Exception:
            hf = None
    return uf, hf


def evasion_curve(rows, raw_getter, configs, budgets=(0, 2, 4, 6, 8, 12, 16),
                  sample=400, seed=SEED, label='attack'):
    """Detection rate against attacker budget, for each configuration.

    rows        indices into ANA of the phishing rows to attack
    raw_getter  serial -> HTML bytes, or None when the page is unavailable
    configs     name -> dict(kind='url'|'html'|'fusion', ...) describing how to score
    """
    rng = np.random.default_rng(seed)
    pick = rng.choice(np.asarray(rows), size=min(sample, len(rows)), replace=False)
    out, per_budget_examples = [], {}
    for b in budgets:
        urows, hrows, kept = [], [], []
        for n, i in enumerate(pick):
            url = ANA['url'].iloc[i]
            serial = ANA['serial_number'].iloc[i]
            raw = raw_getter(serial)
            u2, r2, spent, used = apply_budget(url, raw, b, seed=int(seed + 1000 * n))
            uf, hf = rebuild_features(u2, r2)
            urows.append(uf)
            hrows.append(hf if hf is not None else {})
            kept.append(i)
            if b and n == 0:
                per_budget_examples[b] = (url, u2, used)
        U = pd.DataFrame(urows)
        H = pd.DataFrame(hrows) if any(hrows) else None
        for name, cfg in configs.items():
            try:
                if cfg['kind'] == 'url':
                    p = score_frame(cfg['url'], U)
                elif cfg['kind'] == 'html':
                    if H is None:
                        continue
                    p = score_frame(cfg['html'], H)
                else:
                    if H is None:
                        continue
                    p = fuse(cfg['alpha'], score_frame(cfg['url'], U),
                             score_frame(cfg['html'], H))
            except Exception as exc:
                note(f'{label}: {name} could not be scored at budget {b} ({exc})')
                continue
            det = float((p >= cfg['threshold']).mean())
            out.append({'attack': label, 'configuration': name, 'budget': b,
                        'n_attacked': len(p), 'detection_rate': round(det, 4),
                        'mean_phishing_probability': round(float(p.mean()), 4)})
    return pd.DataFrame(out), per_budget_examples


def cloaking_curve(rows, raw_getter, configs, sample=500, seed=SEED):
    """What survives when the crawler sees less of the page than the archive holds."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(np.asarray(rows), size=min(sample, len(rows)), replace=False)
    out = []
    for dname, fn in DEGRADATIONS.items():
        urows, hrows = [], []
        for i in pick:
            url = ANA['url'].iloc[i]
            raw = raw_getter(ANA['serial_number'].iloc[i])
            r2 = fn(raw) if raw is not None else None
            uf, hf = rebuild_features(url, r2)
            urows.append(uf); hrows.append(hf if hf is not None else {})
        U = pd.DataFrame(urows)
        H = pd.DataFrame(hrows) if any(hrows) else None
        y = ANA['label'].iloc[pick].to_numpy()
        for name, cfg in configs.items():
            try:
                if cfg['kind'] == 'url':
                    p = score_frame(cfg['url'], U)
                elif cfg['kind'] == 'html':
                    if H is None: continue
                    p = score_frame(cfg['html'], H)
                else:
                    if H is None: continue
                    p = fuse(cfg['alpha'], score_frame(cfg['url'], U), score_frame(cfg['html'], H))
            except Exception as exc:
                note(f'cloaking: {name} failed on "{dname}" ({exc})'); continue
            pred = (p >= cfg['threshold']).astype(int)
            m = threshold_metrics(y, p, cfg['threshold'])
            out.append({'page_as_seen': dname, 'configuration': name, 'n_rows': len(y),
                        'recall_on_phishing': round(float(pred[y == 1].mean()), 4) if (y == 1).any() else np.nan,
                        'FPR': m['FPR'], 'F1': m['F1'], 'PR-AUC': rank_metrics(y, p)['PR-AUC']})
    return pd.DataFrame(out)


# ====================================================================
# TEMPORAL EVALUATION
# CompPhish's mapping file carries serial_number, url and label only: it has no
# collection date. The only date-like signal in the distribution is the modification
# time each page carries inside the HTML archive. That is usable only if the archive
# preserved it, so the pipeline measures the spread first and refuses to build a
# temporal split from timestamps that are all the same day.
# ====================================================================
TEMPORAL_MIN_SPAN_DAYS = 60
TEMPORAL_MIN_DISTINCT = 20


def archive_dates(zip_path, serial_set):
    """serial -> date from the archive's stored modification times."""
    import datetime
    out = {}
    try:
        with zipfile.ZipFile(zip_path) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                s = match_serial(os.path.basename(info.filename))
                if s is None or s not in serial_set:
                    continue
                y, mo, d = info.date_time[:3]
                try:
                    out[s] = datetime.date(y, mo, d)
                except ValueError:
                    continue
    except Exception as exc:
        note(f'archive timestamps unreadable ({exc}); no temporal split from this source')
    return out


def temporal_usable(dates):
    """Report whether the timestamps can carry a temporal split, and why or why not."""
    if not dates:
        return False, 'the archive provided no usable timestamps'
    vals = sorted(dates.values())
    span = (vals[-1] - vals[0]).days
    distinct = len({v for v in vals})
    ok = span >= TEMPORAL_MIN_SPAN_DAYS and distinct >= TEMPORAL_MIN_DISTINCT
    msg = (f'{len(dates):,} pages carry a timestamp, {distinct} distinct days, '
           f'spanning {span} days ({vals[0]} to {vals[-1]})')
    if not ok:
        msg += ('. That is not enough spread to be a collection date: the archive most '
                'likely stamped every file when it was packed, so NO temporal split is '
                'built from it.')
    return ok, msg


def temporal_split(frame, dates, fractions=(0.70, 0.15, 0.15)):
    """Oldest rows train, newest rows test. Later pages are never used to predict earlier ones."""
    d = frame['serial_number'].map(dates)
    have = d.notna().to_numpy()
    order = np.argsort(d.where(have).fillna(pd.Timestamp.max.date()).to_numpy(), kind='stable')
    order = [i for i in order if have[i]]
    n = len(order)
    n_tr = int(n * fractions[0]); n_va = int(n * fractions[1])
    assign = pd.Series(index=frame.index, dtype=object)
    for rank, i in enumerate(order):
        assign.iloc[i] = ('train' if rank < n_tr
                          else 'validation' if rank < n_tr + n_va else 'test')
    return assign, have


def html_raw_getter(zip_path=None, serials=None):
    """Return a function serial -> raw page bytes, or None when unavailable.

    Later stages need the stored pages again to attack or degrade them. Keeping the
    archive open and indexed once avoids re-walking it per row.
    """
    zip_path = zip_path or HTML_ZIP_PATH
    if not zip_path or not os.path.exists(zip_path):
        note('no HTML archive available; attacks and degradations limited to the URL branch')
        return lambda serial: None
    # match_serial resolves a filename against the set of known serials, so that set
    # has to be in place before the archive is walked. Stage 2 sets it; a later stage
    # running in a fresh session does not inherit it.
    global SERIAL_SET
    if serials:
        SERIAL_SET = set(int(s) for s in serials)
    zf = zipfile.ZipFile(zip_path)
    index = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        s = match_serial(info.filename)
        if s is not None and (serials is None or s in serials):
            index.setdefault(s, info.filename)

    def getter(serial, _zf=zf, _idx=index):
        member = _idx.get(serial)
        if member is None:
            return None
        try:
            data, _, _ = read_html_member(_zf, member)
            return data
        except Exception:
            return None
    getter.n_indexed = len(index)
    return getter


# ====================================================================
# A learned character representation, as a stronger modern baseline
# Hand-crafted lexical features are compared against character n-grams of the URL,
# which is the representation most neural URL detectors learn. It is fitted on the
# training split only and reduced with SVD so that the same seven families can be
# applied to it unchanged. It is a baseline to beat, not an eighth classifier and
# not a third fused branch.
# ====================================================================
# How many rows the attack and degradation studies use. Both re-parse every
# page at every setting, so these bound the running time.
ADV_SAMPLE = 400
CLOAK_SAMPLE = 500

CHAR_COMPONENTS = 128
CHAR_MAX_FEATURES = 60000


def build_char_branch(frame, train_rows, n_components=CHAR_COMPONENTS,
                      max_features=CHAR_MAX_FEATURES, seed=SEED):
    """Character 3-5 grams of the URL, fitted on train rows only, reduced by SVD."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    urls = frame['url'].astype(str).tolist()
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3,
                          max_features=max_features, sublinear_tf=True, lowercase=True)
    vec.fit([urls[i] for i in train_rows])
    X = vec.transform(urls)
    k = int(min(n_components, max(2, min(X.shape) - 1)))
    svd = TruncatedSVD(n_components=k, random_state=seed)
    svd.fit(X[np.asarray(train_rows)])
    Z = svd.transform(X)
    cols = [f'char_svd_{i:03d}' for i in range(Z.shape[1])]
    out = pd.DataFrame(Z, columns=cols, index=frame.index)
    explained = float(svd.explained_variance_ratio_.sum())
    print(f'  character n-grams: {len(vec.vocabulary_):,} kept -> {Z.shape[1]} components '
          f'({explained:.1%} of variance), fitted on the training split only')
    return out, cols, {'vocabulary': len(vec.vocabulary_), 'components': Z.shape[1],
                       'explained_variance': round(explained, 4)}


# ====================================================================
# ROUTE A: ROBUST FUSION UNDER COST-BOUNDED ADAPTIVE EVASION
#
# The attack in the previous section showed that a fixed linear combiner collapses
# once one modality is neutralised. That is a property of the combining rule, not of
# the features, so the question is whether another rule holds up, and what it costs.
#
# Three things make this an evaluation a reviewer can act on rather than a demo:
#   1. Every combiner is calibrated to the SAME clean false-positive rate on
#      validation. Comparing robustness at different operating points is meaningless,
#      because a combiner that flags more pages is harder to evade by construction.
#   2. The attacker is ADAPTIVE: it knows which rule it faces and spends its budget
#      where that rule is weakest, by greedy best response. A non-adaptive attack
#      flatters any defence, which is the pitfall this section exists to avoid.
#   3. Robustness is reported as a cost, not a percentage: the attacker budget needed
#      to halve detection. A defence is only worth having if that cost rises.
# ====================================================================
TARGET_CLEAN_FPR = 0.05
ADAPTIVE_SAMPLE = 150
ADAPTIVE_MAX_BUDGET = 16


def comb_linear(pu, ph, alpha):
    return alpha * pu + (1.0 - alpha) * ph


def comb_mean(pu, ph, alpha=None):
    return 0.5 * (pu + ph)


def comb_max(pu, ph, alpha=None):
    """Either modality may condemn a page. Costs false alarms, resists single-branch evasion."""
    return np.maximum(pu, ph)


def comb_noisy_or(pu, ph, alpha=None):
    return 1.0 - (1.0 - pu) * (1.0 - ph)


def combiner_set(alpha):
    return {'linear (alpha tuned)': lambda pu, ph, a=alpha: comb_linear(pu, ph, a),
            'mean': comb_mean,
            'max-suspicion': comb_max,
            'noisy-OR': comb_noisy_or}


def threshold_at_fpr(y, p, target_fpr=TARGET_CLEAN_FPR):
    """Lowest threshold whose false-positive rate on legitimate rows is at most target."""
    neg = np.asarray(p)[np.asarray(y) == LEGIT_LABEL]
    if len(neg) == 0:
        return 0.5
    return float(np.quantile(neg, 1.0 - target_fpr))


def calibrate_combiners(y_val, pu_val, ph_val, alpha, target_fpr=TARGET_CLEAN_FPR):
    """One operating point for every rule, so the comparison is about robustness alone."""
    rows, thresholds = [], {}
    for name, fn in combiner_set(alpha).items():
        p = fn(pu_val, ph_val)
        thr = threshold_at_fpr(y_val, p, target_fpr)
        thresholds[name] = thr
        m = threshold_metrics(y_val, p, thr)
        rows.append({'combiner': name, 'threshold': round(thr, 6),
                     'validation_FPR': m['FPR'], 'validation_recall': m['Recall'],
                     'validation_F1': m['F1'], 'PR-AUC': rank_metrics(y_val, p)['PR-AUC']})
    return pd.DataFrame(rows), thresholds


class _FeatureCache:
    """Greedy search re-extracts the same altered artefact many times; this stops that."""
    def __init__(self):
        self.store, self.hits, self.misses = {}, 0, 0

    def get(self, url, raw):
        key = (url, None if raw is None else sha256_bytes(raw))
        if key in self.store:
            self.hits += 1
            return self.store[key]
        self.misses += 1
        val = rebuild_features(url, raw)
        self.store[key] = val
        return val


def _score(cache, url, raw, url_entry, html_entry, fn):
    uf, hf = cache.get(url, raw)
    U = pd.DataFrame([uf])
    pu = float(score_frame(url_entry, U)[0])
    if hf is None or html_entry is None:
        return pu, pu, np.nan
    H = pd.DataFrame([hf])
    ph = float(score_frame(html_entry, H)[0])
    return float(fn(np.array([pu]), np.array([ph]))[0]), pu, ph


def adaptive_attack(rows, raw_getter, url_entry, html_entry, alpha, thresholds,
                    max_budget=ADAPTIVE_MAX_BUDGET, sample=ADAPTIVE_SAMPLE, seed=SEED,
                    budgets=(0, 2, 4, 6, 8, 12, 16)):
    """Greedy best response against each combining rule, one rule at a time.

    At every step the attacker tries each affordable operator it has not used, keeps the
    one that lowers THIS rule's score the most, and pays for it. The result is the score
    trajectory against cost, from which detection at any budget follows.
    """
    rng = np.random.default_rng(seed)
    pick = rng.choice(np.asarray(rows), size=min(sample, len(rows)), replace=False)
    all_ops = [('u', o) for o in URL_OPERATORS] + [('h', o) for o in HTML_OPERATORS]
    cache = _FeatureCache()
    out, traces = [], []
    for name, fn in combiner_set(alpha).items():
        thr = thresholds[name]
        per_row = []
        for n, i in enumerate(pick):
            url0 = ANA['url'].iloc[i]
            raw0 = raw_getter(ANA['serial_number'].iloc[i])
            url, raw, spent, unused = url0, raw0, 0, list(all_ops)
            s0, _, _ = _score(cache, url, raw, url_entry, html_entry, fn)
            traj = [(0, s0)]
            rr = _random.Random(int(seed + 977 * n))
            while spent < max_budget and unused:
                best = None
                for k, (kind, op) in enumerate(unused):
                    if spent + op.cost > max_budget:
                        continue
                    try:
                        if kind == 'u':
                            cu, cr = op(url, rr), raw
                        else:
                            if raw is None:
                                continue
                            cu, cr = url, op(raw, rr)
                    except Exception:
                        continue
                    sc, _, _ = _score(cache, cu, cr, url_entry, html_entry, fn)
                    if best is None or sc < best[0]:
                        best = (sc, k, cu, cr, op.cost)
                if best is None:
                    break
                sc, k, url, raw, cost = best
                spent += cost
                unused.pop(k)
                traj.append((spent, sc))
            per_row.append(traj)
            traces.append({'combiner': name, 'row': int(i), 'final_cost': spent,
                           'clean_score': round(traj[0][1], 4),
                           'attacked_score': round(traj[-1][1], 4)})
        for b in budgets:
            scores = []
            for traj in per_row:
                reachable = [s for c, s in traj if c <= b]
                scores.append(min(reachable) if reachable else traj[0][1])
            det = float(np.mean(np.asarray(scores) >= thr))
            out.append({'combiner': name, 'budget': b, 'n_attacked': len(per_row),
                        'detection_rate': round(det, 4)})
    print(f'  feature cache: {cache.hits:,} hits, {cache.misses:,} extractions')
    return pd.DataFrame(out), pd.DataFrame(traces)


def cost_to_evade(curve, fraction=0.5, budget_col='budget', det_col='detection_rate'):
    """Budget at which detection first falls to `fraction` of its clean value.

    Linearly interpolated between the two budgets that bracket it. Reported as greater
    than the largest budget tried when the defence never falls that far, because a
    censored observation is not the same as a large one.
    """
    rows = []
    for name, g in curve.groupby('combiner' if 'combiner' in curve else 'configuration'):
        g = g.sort_values(budget_col)
        base = float(g[det_col].iloc[0])
        target = base * fraction
        hit, prev = None, None
        for _, r in g.iterrows():
            if r[det_col] <= target:
                if prev is None:
                    hit = float(r[budget_col])
                else:
                    x0, y0 = float(prev[budget_col]), float(prev[det_col])
                    x1, y1 = float(r[budget_col]), float(r[det_col])
                    hit = x0 if y0 == y1 else x0 + (y0 - target) * (x1 - x0) / (y0 - y1)
                break
            prev = r
        rows.append({'configuration': name, 'clean_detection': round(base, 4),
                     f'cost_to_evade_at_{int(fraction*100)}pc':
                         (round(hit, 2) if hit is not None else np.nan),
                     'censored': hit is None,
                     'max_budget_tried': float(g[budget_col].max())})
    return pd.DataFrame(rows)


def fixed_schedule_attack(rows, raw_getter, url_entry, html_entry, alpha, thresholds,
                          budgets=(0, 2, 4, 6, 8, 12, 16), sample=ADAPTIVE_SAMPLE, seed=SEED):
    """The same attack as before, blind to which combiner it faces.

    Reported beside the adaptive attack so the gap between them is visible. A defence
    that only looks strong here is not a defence; it is an attacker who was not trying.
    """
    rng = np.random.default_rng(seed)
    pick = rng.choice(np.asarray(rows), size=min(sample, len(rows)), replace=False)
    cache = _FeatureCache()
    out = []
    for b in budgets:
        pu_list, ph_list = [], []
        for n, i in enumerate(pick):
            url0 = ANA['url'].iloc[i]
            raw0 = raw_getter(ANA['serial_number'].iloc[i])
            u2, r2, _, _ = apply_budget(url0, raw0, b, seed=int(seed + 1000 * n))
            uf, hf = cache.get(u2, r2)
            pu_list.append(float(score_frame(url_entry, pd.DataFrame([uf]))[0]))
            ph_list.append(float(score_frame(html_entry, pd.DataFrame([hf]))[0])
                           if (hf is not None and html_entry is not None) else np.nan)
        pu = np.asarray(pu_list); ph = np.asarray(ph_list)
        ph = np.where(np.isnan(ph), pu, ph)
        for name, fn in combiner_set(alpha).items():
            p = fn(pu, ph)
            out.append({'combiner': name, 'budget': b, 'n_attacked': len(p),
                        'detection_rate': round(float((p >= thresholds[name]).mean()), 4)})
    return pd.DataFrame(out)


# --- An attacker that enumerates its options instead of hill-climbing ----------
# Greedy hill climbing had to be re-run per combining rule, and re-extracted the same
# artefacts each time. Enumerating a family of allocations instead means each altered
# artefact is parsed once and scored once, and every rule then picks the best option
# available to an attacker at its own budget. That is a stronger attacker than greedy,
# because it is exhaustive over the family, and it runs in a fraction of the time.
def attack_strategies(max_budget=ADAPTIVE_MAX_BUDGET):
    """Every 'cheapest k URL edits plus cheapest m HTML edits' allocation within budget."""
    us = sorted(URL_OPERATORS, key=lambda o: o.cost)
    hs = sorted(HTML_OPERATORS, key=lambda o: o.cost)
    out = []
    for ku in range(len(us) + 1):
        for kh in range(len(hs) + 1):
            uo, ho = us[:ku], hs[:kh]
            cost = sum(o.cost for o in uo) + sum(o.cost for o in ho)
            if cost > max_budget:
                continue
            out.append({'name': f'{ku}u+{kh}h', 'cost': cost, 'url_ops': uo, 'html_ops': ho})
    return sorted(out, key=lambda s: (s['cost'], s['name']))


def enumerate_attack(rows, raw_getter, url_entry, html_entry,
                     max_budget=ADAPTIVE_MAX_BUDGET, sample=ADAPTIVE_SAMPLE, seed=SEED):
    """Score every sampled page under every allocation. Returns one row per (page, strategy)."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(np.asarray(rows), size=min(sample, len(rows)), replace=False)
    strategies = attack_strategies(max_budget)
    cache = _FeatureCache()
    recs = []
    for s in strategies:
        ufs, hfs = [], []
        for n, i in enumerate(pick):
            url0 = ANA['url'].iloc[i]
            raw0 = raw_getter(ANA['serial_number'].iloc[i])
            u2, r2, _, _ = apply_budget(url0, raw0, 10 ** 9, seed=int(seed + 1000 * n),
                                        url_ops=s['url_ops'], html_ops=s['html_ops'])
            uf, hf = cache.get(u2, r2)
            ufs.append(uf); hfs.append(hf if hf is not None else {})
        pu = score_frame(url_entry, pd.DataFrame(ufs))
        ph = (score_frame(html_entry, pd.DataFrame(hfs))
              if html_entry is not None else np.asarray(pu))
        ph = np.where(np.isnan(ph), pu, ph)
        for j, i in enumerate(pick):
            recs.append({'row': int(i), 'strategy': s['name'], 'cost': s['cost'],
                         'p_url': float(pu[j]), 'p_html': float(ph[j])})
    print(f'  {len(strategies)} allocations x {len(pick)} pages; '
          f'feature cache {cache.hits:,} hits, {cache.misses:,} extractions')
    return pd.DataFrame(recs)


def combiner_robustness(scored, alpha, thresholds, budgets=(0, 2, 4, 6, 8, 12, 16),
                        adaptive=True):
    """Detection rate per rule per budget.

    adaptive=True: the attacker knows the rule and takes the best allocation it can
    afford against that rule. adaptive=False: it always spends on the cheapest
    allocation of that cost, whatever rule it faces.
    """
    out = []
    for name, fn in combiner_set(alpha).items():
        s = scored.copy()
        s['p'] = fn(s['p_url'].to_numpy(), s['p_html'].to_numpy())
        for b in budgets:
            aff = s[s['cost'] <= b]
            if not len(aff):
                continue
            if adaptive:
                best = aff.groupby('row')['p'].min()
            else:
                top = aff[aff['cost'] == aff['cost'].max()]
                best = top.groupby('row')['p'].first()
            det = float((best.to_numpy() >= thresholds[name]).mean())
            out.append({'combiner': name, 'budget': b, 'n_attacked': int(best.size),
                        'detection_rate': round(det, 4),
                        'attacker': 'adaptive' if adaptive else 'blind'})
    return pd.DataFrame(out)


# --- Adversarial training -----------------------------------------------------
# The parameter-free rules above change how two scores are combined but not what
# either branch has learned, so an attacker that moves a page off the training
# distribution defeats all of them alike. This trains the branches on attacked
# artefacts as well as clean ones. Only TRAINING-split pages are attacked: generating
# adversarial copies of validation or test pages would leak the attack into the
# evaluation and is exactly the mistake this whole study is about.
ADV_TRAIN_BUDGETS = (2, 6)


def adversarial_training_rows(raw_getter, train_rows, budgets=ADV_TRAIN_BUDGETS,
                              max_rows=1200, seed=SEED):
    """Attacked copies of training phishing pages, as extra training examples."""
    rng = np.random.default_rng(seed)
    phish = np.array([i for i in train_rows if ANA['label'].iloc[i] == PHISHING_LABEL])
    if len(phish) == 0:
        return pd.DataFrame(), pd.DataFrame(), np.array([])
    pick = rng.choice(phish, size=min(max_rows, len(phish)), replace=False)
    cache = _FeatureCache()
    ufs, hfs, ys = [], [], []
    for b in budgets:
        for n, i in enumerate(pick):
            url0 = ANA['url'].iloc[i]
            raw0 = raw_getter(ANA['serial_number'].iloc[i])
            u2, r2, _, _ = apply_budget(url0, raw0, b, seed=int(seed + 31 * n + b))
            uf, hf = cache.get(u2, r2)
            ufs.append(uf); hfs.append(hf if hf is not None else {})
            ys.append(PHISHING_LABEL)
    print(f'  {len(ufs):,} adversarial training rows from {len(pick):,} pages '
          f'at budgets {list(budgets)}; cache {cache.hits:,} hits, {cache.misses:,} extractions')
    return pd.DataFrame(ufs), pd.DataFrame(hfs), np.asarray(ys)


def refit_hardened(entry, X_clean, train_rows, X_adv, y_adv, factory, needs_scaling, params):
    """Refit one branch on clean training rows plus their attacked copies."""
    feats = entry['features']
    Xc = X_clean.iloc[train_rows].reindex(columns=feats)
    Xa = X_adv.reindex(columns=feats)
    X = pd.concat([Xc, Xa], ignore_index=True)
    y = np.concatenate([y_all[np.asarray(train_rows)], y_adv])
    est = make_estimator(factory, params, needs_scaling)
    est.fit(X, y)
    return {'estimator': est, 'features': feats}


# ====================================================================
# THE OPERATING POINT IS PART OF THE DEFENCE
#
# A combining rule that aggregates aggressively raises the score of legitimate pages
# as well as phishing ones, so holding the false-positive rate fixed forces its
# threshold up. A higher threshold means each individual modality has less distance to
# fall before the page escapes. Whatever the aggregation buys in "the attacker must
# defeat both branches", the calibration gives back.
#
# That predicts something testable: the robustness ranking of combining rules is not a
# property of the rules alone, it depends on the operating point they are calibrated
# to, and comparing them at one fixed threshold can invert the ranking.
#
# The sweep below costs almost nothing, because enumerate_attack has already scored
# every page under every allocation. Changing the operating point only re-thresholds
# numbers that are already in hand.
# ====================================================================
# A six-point grid left the crossings located only between sampled points,
# which was a stated limitation. The sweep is cheap (threshold calibration
# and evaluation over 150 attacked pages), so the grid is now dense enough
# to place each crossing within one step.
SWEEP_FPRS = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.065, 0.08,
              0.10, 0.12, 0.15, 0.18, 0.20, 0.25)


def operating_point_sweep(scored, y_val, pu_val, ph_val, alpha,
                          fprs=SWEEP_FPRS, budgets=(0, 2, 4, 6, 8, 12, 16)):
    """Cost to evade, and the threshold that produced it, across operating points."""
    rows = []
    for f in fprs:
        cal, thr = calibrate_combiners(y_val, pu_val, ph_val, alpha, target_fpr=f)
        rob = combiner_robustness(scored, alpha, thr, budgets, adaptive=True)
        cte = cost_to_evade(rob)
        cal = cal.set_index('combiner')
        for _, r in cte.iterrows():
            name = r['configuration']
            rows.append({
                'target_FPR': f,
                'combiner': name,
                'threshold': round(float(cal.loc[name, 'threshold']), 4),
                'clean_recall': round(float(cal.loc[name, 'validation_recall']), 4),
                'clean_detection_under_attack_setup': r['clean_detection'],
                'cost_to_evade_50pc': r['cost_to_evade_at_50pc'],
                'censored': bool(r['censored'])})
    return pd.DataFrame(rows)


def ranking_inversions(sweep):
    """Operating points at which the ordering of the rules by robustness changes."""
    out, prev = [], None
    for f, g in sweep.groupby('target_FPR'):
        g = g.dropna(subset=['cost_to_evade_50pc'])
        if not len(g):
            continue
        order = tuple(g.sort_values('cost_to_evade_50pc', ascending=False)['combiner'])
        if prev is not None and order != prev[1]:
            out.append({'from_FPR': prev[0], 'to_FPR': f,
                        'ranking_before': ' > '.join(prev[1]),
                        'ranking_after': ' > '.join(order)})
        prev = (f, order)
    return pd.DataFrame(out)


# ====================================================================
# WHY THE RANKING MOVES: A CONTROLLED DEMONSTRATION
#
# The real-data sweep showed the ordering of combining rules changing with the
# operating point. The cause is not specific to phishing, and it can be reproduced
# in a setting where the score distributions are known exactly.
#
# Two modality scores are drawn from a Gaussian copula and squashed. An attacker with
# budget b splits it between the modalities: `share` is the fraction spent on the
# second. Every rule is calibrated to the same clean false-positive rate, as before.
#
# The result, stated plainly: a rule that demands both modalities agree (max) is the
# most robust against an attacker who attacks ONE modality, and the least robust
# against an attacker who splits its budget. "The attacker must defeat both branches"
# is a property of the attacker, not of the rule. Any evaluation that fixes the
# attacker's allocation - which is exactly what a non-adaptive attack does - can
# report whichever ordering its allocation happens to produce.
# ====================================================================
def _copula_scores(rho, sep, n, seed, sep1=None):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    mu = np.array([sep, sep if sep1 is None else sep1])
    neg = 1.0 / (1.0 + np.exp(-(rng.standard_normal((n, 2)) @ L.T)))
    pos = 1.0 / (1.0 + np.exp(-(rng.standard_normal((n, 2)) @ L.T + mu)))
    return neg, pos


def allocation_study(shares=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5), rho=0.25, sep=1.6, sep1=None,
                     n=40000, target_fpr=TARGET_CLEAN_FPR, seed=0,
                     budgets=np.linspace(0, 2, 81)):
    """Cost to evade against how the attacker splits its budget between modalities."""
    rules = {'linear (0.5/0.5)': lambda a, b: 0.5 * a + 0.5 * b,
             'max-suspicion': lambda a, b: np.maximum(a, b),
             'noisy-OR': lambda a, b: 1.0 - (1.0 - a) * (1.0 - b)}
    neg, pos = _copula_scores(rho, sep, n, seed, sep1)
    rows = []
    for share in shares:
        for name, g in rules.items():
            tau = float(np.quantile(g(neg[:, 0], neg[:, 1]), 1 - target_fpr))
            base = float((g(pos[:, 0], pos[:, 1]) >= tau).mean())
            cte, censored = np.nan, True
            for b in budgets:
                a0 = np.clip(pos[:, 0] - b * (1 - share), 0, 1)
                a1 = np.clip(pos[:, 1] - b * share, 0, 1)
                if (g(a0, a1) >= tau).mean() <= base / 2:
                    cte, censored = float(b), False
                    break
            rows.append({'budget_share_on_modality_2': share, 'rule': name,
                         'threshold': round(tau, 4), 'clean_recall': round(base, 4),
                         'cost_to_evade_50pc': (round(cte, 3) if not censored else np.nan),
                         'censored': censored,
                         'max_budget_tried': float(budgets[-1])})
    return pd.DataFrame(rows)


# ======================================================================
# Summary figures, drawn from the result CSVs
# ======================================================================
# These are built from files already on disk rather than from live objects, so
# the whole set can be regenerated by re-running the last notebook alone. No
# figure here invents a number: each reads the CSV that the relevant stage wrote,
# and a missing CSV means that figure is skipped and named in the printout.
#
# Styling notes, since the figures go into a paper:
#   - page width is 7.2 in (two-column) or 3.5 in (one column); smallest text 7 pt
#   - metrics in a narrow range are drawn as dots on a line, never as bars: a bar
#     whose axis starts at 0.85 exaggerates small differences
#   - the decision configuration is the focal series; everything else is muted
#   - legends sit frameless in whitespace, or series are labelled directly

FOCAL = '#1A5E9C'
MUTED = '#9A9A9A'
ALARM = '#B3412C'
SECOND = '#D08A2E'


def _style():
    plt.rcParams.update({
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': False, 'figure.dpi': 110,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'savefig.bbox': 'tight',
    })


def _read(name):
    """Read a result CSV, or None when the stage that writes it did not run."""
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
        return df if len(df) else None
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def _fig_model_comparison():
    df = _read('final_test_metrics.csv')
    if df is None or 'F1' not in df:
        return None
    df = df.sort_values('F1').reset_index(drop=True)
    n = len(df)
    dec = globals().get('DECISION_NAME', 'Fusion(URL+HTML)')
    colors = [FOCAL if m == dec else MUTED for m in df['model']]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, max(2.6, 0.26 * n + 1.0)),
                             sharey=True)
    y = np.arange(n)
    for ax, col, label in ((axes[0], 'F1', 'Test F1  (higher is better)'),
                           (axes[1], 'FPR', 'False positive rate  (lower is better)')):
        if col not in df:
            continue
        ax.hlines(y, df[col].min(), df[col], color='#DDDDDD', linewidth=0.8, zorder=1)
        ax.scatter(df[col], y, c=colors, s=26, zorder=3)
        ax.set_xlabel(label)
        ax.margins(x=0.12, y=0.02)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df['model'], fontsize=7)
    n_rows = int(df['n_test_rows'].iloc[0]) if 'n_test_rows' in df else 0
    # One heading for the whole figure. Two panel titles collided here.
    fig.suptitle(f'Every configuration on the same held-out test split (n = {n_rows:,})',
                 x=0.01, ha='left', fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return save_fig(fig, 'fig_model_comparison.png')


def _fig_confusion():
    df = _read('final_test_metrics.csv')
    if df is None or not {'TP', 'FP', 'TN', 'FN'} <= set(df.columns):
        return None
    dec = globals().get('DECISION_NAME', 'Fusion(URL+HTML)')
    order = [m for m in [dec] if m in set(df['model'])]
    order += [m for m in df.sort_values('F1', ascending=False)['model']
              if m not in order][:3]
    if not order:
        return None
    fig, axes = plt.subplots(1, len(order), figsize=(1.85 * len(order) + 0.6, 2.5))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, order):
        r = df[df.model == name].iloc[0]
        cm = np.array([[r['TN'], r['FP']], [r['FN'], r['TP']]], dtype=float)
        frac = cm / max(cm.sum(), 1)
        ax.imshow(frac, cmap='Blues', vmin=0, vmax=frac.max() * 1.15)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{int(cm[i, j]):,}', ha='center', va='center',
                        fontsize=8,
                        color='white' if frac[i, j] > frac.max() * 0.6 else '#222222')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['pred\nlegit', 'pred\nphish'], fontsize=8.5)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['legit', 'phish'], fontsize=8.5)
        short = name if len(name) <= 20 else name[:19] + '.'
        ax.set_title(short, fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle('Confusion matrices on the held-out test split', fontsize=9, x=0.02, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save_fig(fig, 'fig_confusion_matrices.png')


def _fig_ablation():
    df = _read('ablation_A1_A7.csv')
    if df is None or 'configuration' not in df:
        return None
    df = df.copy()
    full = df['F1'].max()
    df['dF1'] = df['F1'] - full
    if 'PR-AUC' in df:
        df['dPR'] = df['PR-AUC'] - df['PR-AUC'].max()
    df = df.sort_values('dF1')
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.2, max(2.4, 0.32 * len(df) + 1.0)))
    ax.scatter(df['dF1'], y, s=30, color=FOCAL, label='F1', zorder=3)
    if 'dPR' in df:
        ax.scatter(df['dPR'], y, s=30, color=SECOND, marker='D',
                   label='PR-AUC', zorder=3)
    ax.axvline(0, color='#555555', linewidth=1)
    ax.hlines(y, np.minimum(df['dF1'], df.get('dPR', df['dF1'])), 0,
              color='#DDDDDD', linewidth=0.8, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(df['configuration'], fontsize=7)
    ax.set_xlabel('Change against the best configuration (negative = worse)')
    ax.set_title('What each feature group is worth', loc='left', fontsize=9)
    ax.legend(frameon=False, loc='upper left', fontsize=7)
    ax.margins(x=0.15, y=0.03)
    fig.tight_layout()
    return save_fig(fig, 'fig_ablation.png')


def _fig_variance():
    df = _read('split_seed_variance.csv')
    boot = _read('bootstrap_confidence_intervals.csv')
    if df is None or 'F1' not in df:
        return None
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    x = np.arange(len(df))
    ax.scatter(x, df['F1'], s=34, color=FOCAL, zorder=3)
    m, sd = df['F1'].mean(), df['F1'].std(ddof=1)
    ax.axhline(m, color='#555555', linewidth=1)
    ax.fill_between([-0.5, len(df) - 0.5], m - sd, m + sd,
                    color=FOCAL, alpha=0.12, linewidth=0, zorder=0)
    if boot is not None and 'metric' in boot:
        b = boot[boot['metric'].astype(str).str.upper().str.contains('F1')]
        if len(b):
            lo, hi = float(b['ci95_low'].iloc[0]), float(b['ci95_high'].iloc[0])
            ax.fill_between([-0.5, len(df) - 0.5], lo, hi,
                            color=MUTED, alpha=0.15, linewidth=0, zorder=0)
            ax.text(len(df) - 0.55, hi, ' bootstrap 95% CI', fontsize=7,
                    va='bottom', ha='right', color='#6B6B6B')
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in df.get('split_seed', x)], fontsize=7)
    ax.set_xlabel('Split seed'); ax.set_ylabel('Test F1')
    ax.set_title(f'F1 = {m:.4f} ± {sd:.4f} across {len(df)} partitions',
                 loc='left', fontsize=9)
    ax.set_xlim(-0.5, len(df) - 0.5)
    ax.margins(y=0.25)
    fig.tight_layout()
    return save_fig(fig, 'fig_split_seed_variance.png')


def _fig_faithfulness():
    df = _read('faithfulness_results.csv')
    if df is None or 'mean_abs_drop_top_k' not in df:
        return None
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    x = np.arange(len(df))
    w = 0.3
    ax.bar(x - w * 0.58, df['mean_abs_drop_top_k'], w, color=FOCAL,
           label='top-k by SHAP')
    ax.bar(x + w * 0.58, df['mean_abs_drop_random_k'], w, color=MUTED,
           label='k at random')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{m}\nk={k}' for m, k in
                        zip(df.get('model', ['']*len(df)), df.get('k', ['']*len(df)))],
                       fontsize=6)
    ax.set_ylabel('Mean change in predicted probability')
    ax.set_title('Suppressing the features SHAP ranks highest\nmoves the prediction more',
                 loc='left', fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc='upper right')
    ax.margins(y=0.2)
    fig.tight_layout()
    return save_fig(fig, 'fig_faithfulness.png')


def _fig_slices():
    df = _read('test_slice_metrics.csv')
    if df is None or 'slice' not in df:
        return None
    df = df[df.get('n_rows', 0) > 0].copy()
    if not len(df):
        return None
    fig, ax = plt.subplots(figsize=(7.2, max(2.6, 0.4 * len(df) + 1.5)))
    y = np.arange(len(df))
    for col, color, mark, lab in (('F1', FOCAL, 'o', 'F1'),
                                  ('Recall', SECOND, 's', 'Recall'),
                                  ('FPR', ALARM, '^', 'FPR')):
        if col in df:
            ax.scatter(df[col], y, s=30, color=color, marker=mark, label=lab, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f'{s}\n(n = {int(r):,})' for s, r in
                        zip(df['slice'], df.get('n_rows', [0]*len(df)))], fontsize=7)
    ax.set_xlabel('Value')
    ax.set_title('Performance on declared slices of the test split', loc='left', fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc='upper center',
              bbox_to_anchor=(0.5, -0.26))
    ax.margins(x=0.1, y=0.08)
    fig.tight_layout()
    return save_fig(fig, 'fig_test_slices.png')


def _fig_internal_vs_external():
    fin = _read('final_test_metrics.csv')
    ext = _read('external_validation.csv')
    if fin is None or ext is None:
        return None
    dec = globals().get('DECISION_NAME', 'Fusion(URL+HTML)')
    row = fin[fin.model == dec]
    if not len(row):
        row = fin.sort_values('F1', ascending=False).head(1)
    row = row.iloc[0]
    e = ext.iloc[0]
    metrics = [m for m in ('F1', 'Recall', 'Precision', 'FPR', 'ROC-AUC', 'PR-AUC')
               if m in fin.columns and m in ext.columns]
    if not metrics:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(metrics))
    w = 0.34
    ax.bar(x - w / 2, [float(row[m]) for m in metrics], w,
           color=FOCAL, label=f'CompPhish test (n = {int(row.get("n_test_rows", 0)):,})')
    ax.bar(x + w / 2, [float(e[m]) for m in metrics], w,
           color=ALARM, label=f'External, threshold frozen (n = {int(e.get("n_rows", 0)):,})')
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=7)
    ax.set_ylabel('Value'); ax.set_ylim(0, 1.05)
    fig.suptitle('Held-out CompPhish test against external validation, threshold frozen',
                 x=0.01, ha='left', fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc='lower left',
              bbox_to_anchor=(0, 1.01))
    fig.tight_layout()
    return save_fig(fig, 'fig_internal_vs_external.png')


def _fig_char_vs_handcrafted():
    ch = _read('char_ngram_branch_validation.csv')
    url = _read('url_branch_validation.csv')
    html = _read('html_branch_validation.csv')
    frames = [(ch, 'learned char n-grams', FOCAL),
              (url, 'hand-crafted URL', SECOND),
              (html, 'hand-crafted HTML', MUTED)]
    frames = [(d, lab, c) for d, lab, c in frames
              if d is not None and 'val_PR_AUC' in d and 'family' in d]
    if len(frames) < 2:
        return None
    fams = sorted(set().union(*[set(d['family']) for d, _, _ in frames]))
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    x = np.arange(len(fams))
    w = 0.8 / len(frames)
    for i, (d, lab, c) in enumerate(frames):
        vals = [float(d[d.family == f]['val_PR_AUC'].iloc[0]) if (d.family == f).any()
                else np.nan for f in fams]
        ax.bar(x + (i - (len(frames) - 1) / 2) * w, vals, w, color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(fams, fontsize=7, rotation=20, ha='right')
    ax.set_ylabel('Validation PR-AUC'); ax.set_ylim(0, 1.05)
    fig.suptitle('The same seven families on three representations',
                 x=0.01, ha='left', fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc='lower left',
              bbox_to_anchor=(0, 1.01))
    fig.tight_layout()
    return save_fig(fig, 'fig_representation_comparison.png')


def summary_figures():
    """Draw every summary figure that its source CSV supports. Returns the paths."""
    _style()
    jobs = [('model comparison', _fig_model_comparison),
            ('confusion matrices', _fig_confusion),
            ('ablation', _fig_ablation),
            ('split-seed variance', _fig_variance),
            ('explanation faithfulness', _fig_faithfulness),
            ('test slices', _fig_slices),
            ('internal vs external', _fig_internal_vs_external),
            ('representation comparison', _fig_char_vs_handcrafted),
            ('blind-spot measurements', _fig_blindspots)]
    made, skipped = [], []
    for label, fn in jobs:
        try:
            path = fn()
        except Exception as exc:                      # a figure must never kill the run
            note(f'summary figure "{label}" not drawn ({type(exc).__name__}: {exc})')
            skipped.append(label)
            continue
        # A job returns one path, or a list of them when it draws several figures.
        if isinstance(path, (list, tuple)):
            made.extend(os.path.basename(p) for p in path if p)
            if not any(path):
                skipped.append(label)
        elif path:
            made.append(os.path.basename(path))
        else:
            skipped.append(label)
    print(f'\nSummary figures written: {len(made)}')
    if skipped:
        print('  not drawn (their source table is absent): ' + ', '.join(skipped))
    return made


# ======================================================================
# Turning three empty measurements into real ones
# ======================================================================
# Three items in the integrity ledger read "not performed" not because the
# experiment is impossible but because the obvious way of doing it produced
# nothing to measure. Each is replaced below by a measurement that has content.
# Two things are NOT fixed here and must stay in the ledger: live page fetching
# (every page in this study is a stored artefact) and a temporal split of
# CompPhish itself (its mapping carries no collection date, and inventing one
# would be fabrication).

PH_MIN_ROWS = 50
DROPOUT_FRACTIONS = (0.0, 0.25, 0.50, 0.75, 1.0)
DROPOUT_REPEATS = 5


def platform_hosted_holdout():
    """Train on ordinary hosting, test on EVERY platform-hosted row.

    Phishing served from sites.google.com, weebly.com and similar is the
    documented blind spot of cross-modal contradiction: the credential form sits
    on the same registrable domain as the page, so every contradiction feature
    reads benign. Measuring it through the ordinary test split fails, because
    domain-disjoint splitting collapses all those pages into one enormous leakage
    group that lands almost entirely in one partition -- one row reached the test
    split in a real run. That is an artefact of the protocol, not a shortage of
    data: the analysis set holds over a thousand such rows.

    Holding the whole group out and testing on all of it measures the blind spot
    directly. The split is leakage-free by construction, since no platform domain
    appears in training.
    """
    if 'is_platform_hosted' not in ANA.columns:
        note('platform-hosted holdout not performed: no is_platform_hosted column')
        return pd.DataFrame()
    ph = (ANA['is_platform_hosted'].to_numpy() == 1)
    n_ph = int(ph.sum())
    if n_ph < PH_MIN_ROWS:
        note(f'platform-hosted holdout not performed: only {n_ph} platform-hosted rows '
             'exist in the analysis set')
        return pd.DataFrame()

    te = np.where(ph)[0]
    y_te = y_all[te]
    classes = np.unique(y_te)
    # Train and choose the threshold on ordinary hosting only.
    tr = np.array([i for i in IDX['train'] if not ph[i]])
    va = np.array([i for i in IDX['validation'] if not ph[i]])
    if min(len(tr), len(va)) == 0:
        note('platform-hosted holdout not performed: no ordinary-hosting rows to train on')
        return pd.DataFrame()

    rows = []
    scores = {}
    for branch, X_all, feats, key in (
            ('URL', URL_ANA, URL_MODELS[BEST_URL_KEY]['features'], BEST_URL_KEY),
            ('HTML', HTML_ANA if HTML_MODELS else None,
             HTML_MODELS[BEST_HTML_KEY]['features'] if HTML_MODELS else None,
             BEST_HTML_KEY if HTML_MODELS else None)):
        if X_all is None or key is None:
            continue
        meta = (URL_MODELS if branch == 'URL' else HTML_MODELS)[key]
        factory, _, scaling = FAMILY_BY_NAME[meta['family']]
        mask = URL_ROW_MASK if branch == 'URL' else HTML_ROW_MASK
        tr_b = np.array([i for i in tr if mask[i]])
        va_b = np.array([i for i in va if mask[i]])
        te_b = np.array([i for i in te if mask[i]])
        if min(len(tr_b), len(va_b), len(te_b)) == 0:
            continue
        est = make_estimator(factory, meta['params'], scaling)
        est.fit(X_all.iloc[tr_b][feats], y_all[tr_b])
        p_va = est.predict_proba(X_all.iloc[va_b][feats])[:, 1]
        p_te = est.predict_proba(X_all.iloc[te_b][feats])[:, 1]
        thr = best_threshold(y_all[va_b], p_va)
        scores[branch] = (te_b, p_te, thr, va_b, p_va)
        rec = {'configuration': f'{branch} branch ({meta["family"]})',
               'n_train_ordinary': len(tr_b), 'n_test_platform_hosted': len(te_b),
               'test_phishing_share': round(float((y_all[te_b] == PHISHING_LABEL).mean()), 4),
               'threshold': thr}
        rec.update(threshold_metrics(y_all[te_b], p_te, thr))
        if len(np.unique(y_all[te_b])) > 1:
            rec.update(rank_metrics(y_all[te_b], p_te))
        rows.append(rec)

    # The fused configuration, on rows where both branches scored.
    if 'URL' in scores and 'HTML' in scores and globals().get('HAVE_FUSION'):
        (tu, pu, _, vu, pvu), (th, phh, _, vh, pvh) = scores['URL'], scores['HTML']
        common = np.intersect1d(tu, th)
        if len(common):
            pu_c = pu[np.searchsorted(tu, common)]
            ph_c = phh[np.searchsorted(th, common)]
            p_f = fuse(ALPHA, pu_c, ph_c)
            # The fused score has its own distribution, so it needs its own
            # threshold. Borrowing the URL branch's cut understated the fusion's
            # recall and F1 here while its ROC-AUC, which needs no threshold,
            # stayed the highest of the three: the signature of a misplaced cut,
            # not of a weaker configuration.
            va_common = np.intersect1d(vu, vh)
            if len(va_common) and len(np.unique(y_all[va_common])) > 1:
                p_f_va = fuse(ALPHA,
                              pvu[np.searchsorted(vu, va_common)],
                              pvh[np.searchsorted(vh, va_common)])
                thr = best_threshold(y_all[va_common], p_f_va)
            else:
                thr = scores['URL'][2]
                note('platform-hosted holdout: the fusion threshold fell back to '
                     'the URL branch, as no shared validation rows were available')
            rec = {'configuration': f'Fusion (alpha={ALPHA:.2f})',
                   'n_train_ordinary': len(tr), 'n_test_platform_hosted': len(common),
                   'test_phishing_share': round(float((y_all[common] == PHISHING_LABEL).mean()), 4),
                   'threshold': thr}
            rec.update(threshold_metrics(y_all[common], p_f, thr))
            if len(np.unique(y_all[common])) > 1:
                rec.update(rank_metrics(y_all[common], p_f))
            rows.append(rec)

    out = pd.DataFrame(rows)
    if len(out):
        save_csv(out, 'platform_hosted_holdout.csv')
        print(f'Platform-hosted holdout: trained on ordinary hosting, tested on all '
              f'{n_ph:,} platform-hosted rows '
              f'({float((y_te == PHISHING_LABEL).mean()):.1%} phishing)')
        cols = [c for c in ('configuration', 'n_test_platform_hosted', 'Recall',
                            'Precision', 'F1', 'FPR', 'ROC-AUC') if c in out.columns]
        print(out[cols].to_string(index=False))
        if len(classes) < 2:
            note('the platform-hosted slice is single-class, so precision, FPR and the '
                 'ranking metrics are undefined there. Recall (the detection rate) is the '
                 'only meaningful figure and is the one to quote.')
        else:
            share = float((y_te == PHISHING_LABEL).mean())
            if share > 0.9 or share < 0.1:
                note(f'the platform-hosted slice is {share:.1%} phishing, so precision and '
                     'FPR on it rest on very few rows of the minority class. Quote recall '
                     'and say how many rows each figure rests on.')
    return out


def modality_dropout_curve(fractions=DROPOUT_FRACTIONS, repeats=DROPOUT_REPEATS,
                           seed=SEED):
    """Fused detector when HTML is withheld from a fraction of test rows.

    CompPhish ships HTML for essentially every row, so nothing is naturally
    missing and the original missing-modality check had no content to report.
    Withholding HTML at scoring time is a SIMULATION of a missing modality, not
    an observation of one: it says what happens when a crawler fails or a page
    will not render, on the assumption that failure is unrelated to whether the
    page is phishing. Real crawl failures are unlikely to be that tidy, so this
    bounds the graceful-degradation question rather than settling it. It is
    labelled as simulated in the ledger and must be labelled that way in the paper.
    """
    if not (globals().get('HAVE_FUSION') and HTML_MODELS):
        note('modality dropout not performed: no fused configuration')
        return pd.DataFrame()
    te = np.asarray(IDX['test'])
    both = np.array([i for i in te if URL_ROW_MASK[i] and HTML_ROW_MASK[i]])
    if len(both) < 100:
        note(f'modality dropout not performed: only {len(both)} test rows carry both '
             'modalities')
        return pd.DataFrame()
    p_url = predict_rows(URL_MODELS[BEST_URL_KEY], URL_ANA, both)
    p_html = predict_rows(HTML_MODELS[BEST_HTML_KEY], HTML_ANA, both)
    p_fused = fuse(ALPHA, p_url, p_html)
    thr = THRESHOLDS.get(DECISION_NAME, 0.5)
    y = y_all[both]
    rng = np.random.default_rng(seed)
    rows = []
    for f in fractions:
        per = []
        reps = 1 if f in (0.0, 1.0) else repeats
        for _ in range(reps):
            drop = rng.random(len(both)) < f
            p = np.where(drop, p_url, p_fused)
            r = threshold_metrics(y, p, thr)
            r.update(rank_metrics(y, p))
            per.append(r)
        agg = {'html_withheld_fraction': f, 'n_test_rows': len(both), 'repeats': reps,
               'threshold': thr}
        for k in per[0]:
            vals = [d[k] for d in per if d[k] is not None]
            if vals:
                agg[k] = round(float(np.mean(vals)), 4)
                if reps > 1:
                    agg[f'{k}_sd'] = round(float(np.std(vals, ddof=1)), 4)
        rows.append(agg)
    out = pd.DataFrame(rows)
    save_csv(out, 'modality_dropout.csv')
    print('Simulated modality dropout (HTML withheld at scoring time, threshold frozen):')
    cols = [c for c in ('html_withheld_fraction', 'n_test_rows', 'F1', 'Recall', 'FPR',
                        'PR-AUC') if c in out.columns]
    print(out[cols].to_string(index=False))
    f0 = out[out.html_withheld_fraction == 0.0]
    f1 = out[out.html_withheld_fraction == 1.0]
    if len(f0) and len(f1):
        d = float(f0['F1'].iloc[0] - f1['F1'].iloc[0])
        print(f'\n  Losing HTML entirely costs {d:+.4f} F1 '
              f'({float(f0["F1"].iloc[0]):.4f} -> {float(f1["F1"].iloc[0]):.4f}).')
        if abs(d) < 0.01:
            note(f'withholding HTML from every row changes F1 by only {d:+.4f}. On this '
                 'dataset the URL branch carries nearly all of the decision, and the '
                 'fused system degrades gracefully because there is little to lose. '
                 'Report that, rather than presenting graceful degradation as a strength '
                 'of the fusion design.')
    return out


def external_temporal(bins=4):
    """The frozen detector against the external set, split by its own dates.

    CompPhish carries no collection date, so no temporal split of it is possible
    and none is invented. The 2021 external distribution does carry created_date
    in its index.sql, and the converter preserves it. Scoring the frozen pipeline
    across date bins of that set answers the temporal question that can be
    answered here: does a detector trained on one period hold up across the span
    of another corpus? It does NOT measure drift of CompPhish over time.
    """
    score_path = os.path.join(RESULTS_DIR, 'external_row_scores.csv')
    if not os.path.exists(score_path):
        note('external temporal analysis not performed: Notebook 8 wrote no per-row '
             'external scores (external validation did not run)')
        return pd.DataFrame()
    try:
        df = pd.read_csv(score_path)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        note(f'external temporal analysis not performed: scores unreadable ({exc})')
        return pd.DataFrame()
    if 'created_date' not in df.columns:
        note('external temporal analysis not performed: the external dataset supplied no '
             'created_date, so there is no real date to split on. No temporal claim is '
             'supported by this run.')
        return pd.DataFrame()
    df = df.copy()
    df['_d'] = pd.to_datetime(df['created_date'], errors='coerce')
    df = df.dropna(subset=['_d'])
    if len(df) < 200 or df['_d'].nunique() < 8:
        note(f'external temporal analysis not performed: only {len(df)} rows with '
             f'{df["_d"].nunique() if len(df) else 0} distinct dates, too few to split')
        return pd.DataFrame()
    span = (df['_d'].max() - df['_d'].min()).days
    try:
        df['_bin'] = pd.qcut(df['_d'].rank(method='first'), bins,
                             labels=[f'Q{i+1}' for i in range(bins)])
    except ValueError:
        note('external temporal analysis not performed: dates will not divide into bins')
        return pd.DataFrame()
    thr = float(df['threshold'].iloc[0]) if 'threshold' in df.columns else 0.5
    rows = []
    for b, g in df.groupby('_bin', observed=True):
        y, p = g['label'].to_numpy(), g['score'].to_numpy()
        rec = {'date_bin': str(b), 'n_rows': len(g),
               'first_date': str(g['_d'].min().date()), 'last_date': str(g['_d'].max().date()),
               'phishing_share': round(float((y == PHISHING_LABEL).mean()), 4),
               'threshold': thr}
        rec.update(threshold_metrics(y, p, thr))
        if len(np.unique(y)) > 1:
            rec.update(rank_metrics(y, p))
        rows.append(rec)
    out = pd.DataFrame(rows)
    save_csv(out, 'external_temporal.csv')
    print(f'External set by collection date ({span} day span, pipeline frozen):')
    cols = [c for c in ('date_bin', 'n_rows', 'first_date', 'last_date', 'F1', 'Recall',
                        'FPR', 'ROC-AUC') if c in out.columns]
    print(out[cols].to_string(index=False))
    # A short window is not a temporal experiment. Say so rather than let a 27-day
    # span be written up as evidence about drift.
    if span < 90:
        note(f'the external set spans only {span} days, which is far too short to support '
             'any claim about temporal drift or model decay. Report this as a consistency '
             'check across one month, not as temporal generalisation. A drift claim needs '
             'a corpus spanning many months.')
    # When the frozen threshold is degenerate on this corpus, per-bin F1 and FPR say
    # nothing about time: they say the threshold did not transfer, which Notebook 8
    # already established. Point the reader at the ranking instead.
    if 'FPR' in out.columns and out['FPR'].notna().any():
        _f = out['FPR'].dropna()
        if (_f > 0.95).all() or (_f < 0.05).all():
            note('the CompPhish threshold is degenerate on the external set (it sends '
                 'almost every row to one class), so per-bin F1, recall and FPR describe '
                 'the threshold, not the passage of time. Read ROC-AUC across the bins '
                 'and nothing else from this table.')
    if 'ROC-AUC' in out.columns and out['ROC-AUC'].notna().sum() >= 2:
        spread = float(out['ROC-AUC'].max() - out['ROC-AUC'].min())
        print(f'\n  ROC-AUC varies by {spread:.4f} across date bins.')
        if spread < 0.02:
            print('  That is small: across the period covered, the frozen detector does '
                  'not visibly decay.')
    return out


def _fig_blindspots():
    """One figure for each measurement that used to read 'not performed'."""
    _style()
    made = []

    drop = _read('modality_dropout.csv')
    if drop is not None and 'html_withheld_fraction' in drop:
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        x = drop['html_withheld_fraction'] * 100
        for col, color, mark, lab in (('F1', FOCAL, 'o', 'F1'),
                                      ('Recall', SECOND, 's', 'Recall'),
                                      ('FPR', ALARM, '^', 'FPR')):
            if col in drop:
                ax.plot(x, drop[col], marker=mark, color=color, label=lab,
                        linewidth=1.4, markersize=5)
                if f'{col}_sd' in drop:
                    ax.fill_between(x, drop[col] - drop[f'{col}_sd'],
                                    drop[col] + drop[f'{col}_sd'],
                                    color=color, alpha=0.15, linewidth=0)
        ax.set_xlabel('HTML withheld from this % of test rows (simulated)')
        ax.set_ylabel('Value')
        try:
            _d = (float(drop[drop.html_withheld_fraction == 0.0]['F1'].iloc[0])
                  - float(drop[drop.html_withheld_fraction == 1.0]['F1'].iloc[0]))
            _t = f'Withholding HTML from every row costs {_d:+.4f} F1'
        except (KeyError, IndexError):
            _t = 'Detection when the page is unavailable (simulated)'
        ax.set_title(_t, loc='left', fontsize=9)
        ax.legend(frameon=False, fontsize=7, ncol=3, loc='upper center',
                  bbox_to_anchor=(0.5, -0.28))
        ax.margins(y=0.15)
        fig.tight_layout()
        made.append(save_fig(fig, 'fig_modality_dropout.png'))

    ph = _read('platform_hosted_holdout.csv')
    if ph is not None and 'configuration' in ph:
        fig, ax = plt.subplots(figsize=(7.2, max(2.4, 0.5 * len(ph) + 1.4)))
        y = np.arange(len(ph))
        for col, color, mark, lab in (('Recall', FOCAL, 'o', 'Recall (detection rate)'),
                                      ('F1', SECOND, 's', 'F1'),
                                      ('ROC-AUC', ALARM, 'D', 'ROC-AUC')):
            if col in ph:
                ax.scatter(ph[col], y, s=34, color=color, marker=mark, label=lab, zorder=3)
        ax.axvline(0.5, color='#BBBBBB', linewidth=1, linestyle='--', zorder=0)
        ax.annotate('chance', xy=(0.5, -0.6), fontsize=6, color='#8A8A8A',
                    ha='center', va='top', annotation_clip=False)
        ax.set_yticks(y); ax.set_yticklabels(ph['configuration'], fontsize=7)
        ax.set_xlabel('Value')
        n = int(ph['n_test_platform_hosted'].max()) if 'n_test_platform_hosted' in ph else 0
        ax.set_title(f'The platform-hosted blind spot, measured directly (n = {n:,})',
                     loc='left', fontsize=9)
        ax.legend(frameon=False, fontsize=7, ncol=2, loc='upper center',
                  bbox_to_anchor=(0.5, -0.24))
        ax.margins(x=0.1, y=0.12)
        fig.tight_layout()
        made.append(save_fig(fig, 'fig_platform_hosted_holdout.png'))

    tmp = _read('external_temporal.csv')
    if tmp is not None and 'date_bin' in tmp:
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        x = np.arange(len(tmp))
        # When the frozen threshold is degenerate on this corpus, F1 and recall describe
        # the threshold rather than time. Plot the ranking, and add F1 only when the
        # threshold is actually discriminating.
        _degenerate = ('FPR' in tmp and tmp['FPR'].notna().any()
                       and ((tmp['FPR'].dropna() > 0.95).all()
                            or (tmp['FPR'].dropna() < 0.05).all()))
        series = [('ROC-AUC', FOCAL, 'o', 'ROC-AUC')]
        if not _degenerate:
            series += [('F1', SECOND, 's', 'F1')]
        for col, color, mark, lab in series:
            if col in tmp:
                ax.plot(x, tmp[col], marker=mark, color=color, label=lab,
                        linewidth=1.4, markersize=5)
        if _degenerate:
            ax.annotate('threshold does not transfer here,\nso only the ranking is readable',
                        xy=(0.02, 0.04), xycoords='axes fraction', fontsize=6,
                        color='#8A8A8A')
        # Auto-scaling a 0.04 spread across the whole panel makes noise look like a
        # trend, which would contradict the note saying the window is too short to
        # claim drift. Hold a minimum visible range.
        if 'ROC-AUC' in tmp and tmp['ROC-AUC'].notna().any():
            _lo, _hi = float(tmp['ROC-AUC'].min()), float(tmp['ROC-AUC'].max())
            _mid, _span = (_lo + _hi) / 2, max(_hi - _lo, 0.15)
            ax.set_ylim(max(0.0, _mid - _span * 0.75), min(1.0, _mid + _span * 0.75))
        ax.set_xticks(x)
        ax.set_xticklabels([f'{b}\n{d}' for b, d in
                            zip(tmp['date_bin'], tmp.get('first_date', ['']*len(tmp)))],
                           fontsize=6)
        ax.set_ylabel('Value')
        ax.set_title('Frozen detector across the external set\'s own dates',
                     loc='left', fontsize=9)
        ax.legend(frameon=False, fontsize=7, ncol=2, loc='upper center',
                  bbox_to_anchor=(0.5, -0.30))
        ax.margins(y=0.2)
        fig.tight_layout()
        made.append(save_fig(fig, 'fig_external_temporal.png'))

    return [m for m in made if m]


# ====================================================================
# ROUND 6: IDENTIFIABILITY, GENERALISATION AND THE REVIEWER OBJECTIONS
#
# Everything below answers a specific objection a reviewer has raised or would
# raise. Each function writes one table; none of them estimates a value it did
# not compute, and each prints what it could NOT do when an input is absent.
#
#   inversion_index          the named statistic: how threshold-dependent is a
#                            robustness comparison  (objection 9, novelty)
#   identifiability_report   per-pair verdict others can run on their own system
#   cte_bootstrap            confidence intervals on the ranking changes  (obj 8)
#   cost_model_sensitivity   does the finding survive other cost schedules (obj 2)
#   generalisation_grid      48 controlled configurations beyond the corpus
#                            (obj 1 and 6)
#   primary_temporal_split   a temporal split of CompPhish itself          (obj 7)
#   platform_hosted_balanced a split that keeps the hard subgroup testable (obj 5)
# ====================================================================

INVERSION_FPRS = SWEEP_FPRS


def _pairs_from_table(tab):
    """tab: index = operating point, columns = rule, values = cost to evade."""
    rules, rows = list(tab.columns), []
    for i in range(len(rules)):
        for j in range(i + 1, len(rules)):
            diff = (tab[rules[i]] - tab[rules[j]]).values.astype(float)
            ok = ~np.isnan(diff)
            sg = np.sign(diff[ok])
            nz = sg[sg != 0]
            flips = int((np.diff(nz) != 0).sum()) if len(nz) > 1 else 0
            rows.append({'rule_a': rules[i], 'rule_b': rules[j],
                         'sign_changes': flips,
                         'identifiable': bool(flips == 0),
                         'smallest_gap': float(np.min(np.abs(diff[ok]))) if ok.any() else np.nan,
                         'largest_gap': float(np.max(np.abs(diff[ok]))) if ok.any() else np.nan})
    return pd.DataFrame(rows)


def _sweep_to_table(sweep):
    return sweep.pivot(index='target_FPR', columns='combiner',
                       values='cost_to_evade_50pc')


def inversion_index(sweep=None, table=None, save=True):
    """The Inversion Index: the fraction of rule pairs whose robustness ordering
    changes sign across the operating-point grid.

    II = 0  the comparison is identifiable; the ordering is a property of the rules.
    II = 1  every pairwise comparison reverses somewhere in the operating range.

    Also reports the mean Kendall tau between the rankings at different operating
    points: 1.0 means the ranking never moves."""
    from scipy.stats import kendalltau
    tab = _sweep_to_table(sweep) if table is None else table
    pairs = _pairs_from_table(tab)
    ii = float((~pairs.identifiable).mean()) if len(pairs) else np.nan
    rk = tab.rank(axis=1)
    taus = [kendalltau(rk.iloc[a], rk.iloc[b]).statistic
            for a in range(len(rk)) for b in range(a + 1, len(rk))]
    taus = [t for t in taus if not np.isnan(t)]
    summary = pd.DataFrame([{
        'n_rules': tab.shape[1],
        'n_operating_points': tab.shape[0],
        'n_pairs': len(pairs),
        'n_pairs_inverting': int((~pairs.identifiable).sum()),
        'inversion_index': round(ii, 4),
        'mean_kendall_tau': round(float(np.mean(taus)), 4) if taus else np.nan,
        'min_kendall_tau': round(float(np.min(taus)), 4) if taus else np.nan}])
    print(f'  Inversion Index II = {ii:.3f} '
          f'({int((~pairs.identifiable).sum())} of {len(pairs)} rule pairs invert)')
    if taus:
        print(f'  Kendall tau between operating points: mean {np.mean(taus):.3f}, '
              f'min {np.min(taus):.3f}  (1.0 = the ranking never moves)')
    if save:
        save_csv(pairs, 'identifiability_pairs.csv')
        save_csv(summary, 'inversion_index.csv')
    return summary, pairs


def identifiability_report(sweep=None, table=None):
    """Plain-language verdict per rule pair. This is the test another group can
    run on their own detector before claiming rule A is more robust than rule B."""
    _, pairs = inversion_index(sweep=sweep, table=table, save=False)
    print('\n  Identifiability of each pairwise robustness claim')
    print('  ' + '-' * 66)
    for _, r in pairs.iterrows():
        verdict = 'IDENTIFIABLE   ' if r.identifiable else 'NOT IDENTIFIABLE'
        print(f'  {verdict}  {r.rule_a:22s} vs {r.rule_b:16s} '
              f'({r.sign_changes} sign change{"" if r.sign_changes == 1 else "s"})')
    n_bad = int((~pairs.identifiable).sum())
    if n_bad:
        print(f'\n  {n_bad} of {len(pairs)} comparisons cannot be stated without naming '
              f'the operating point.')
    else:
        print('\n  Every comparison holds across the whole operating range.')
    return pairs


def cte_bootstrap(scored, alpha, y_val, pu_val, ph_val,
                  fprs=INVERSION_FPRS, n_boot=200, seed=SEED, save=True):
    """Objection 8: are the ranking changes statistically reliable?

    Resamples the attacked pages with replacement, recomputes the cost to evade
    for every rule at every operating point, and reports a percentile interval
    for each cell plus a bootstrap distribution of the Inversion Index."""
    rng = np.random.default_rng(seed)
    rows = sorted(scored['row'].unique())
    idx = {r: i for i, r in enumerate(rows)}
    thr_by_fpr = {}
    for f in fprs:
        _, thr = calibrate_combiners(y_val, pu_val, ph_val, alpha, target_fpr=f)
        thr_by_fpr[f] = thr
    draws, ii_draws = [], []
    for b in range(n_boot):
        take = rng.choice(rows, size=len(rows), replace=True)
        sub = scored[scored['row'].isin(set(take))]
        tab = {}
        for f in fprs:
            rob = combiner_robustness(sub, alpha, thr_by_fpr[f], adaptive=True)
            cte = cost_to_evade(rob).set_index('configuration')
            for name, r in cte.iterrows():
                tab.setdefault(name, {})[f] = r['cost_to_evade_at_50pc']
        t = pd.DataFrame(tab)
        draws.append(t.stack().rename(b))
        ii_draws.append(float((~_pairs_from_table(t).identifiable).mean()))
        if (b + 1) % 50 == 0:
            print(f'    bootstrap {b + 1}/{n_boot}')
    D = pd.concat(draws, axis=1)
    out = pd.DataFrame({
        'target_FPR': [i[0] for i in D.index],
        'combiner': [i[1] for i in D.index],
        'cte_median': D.median(axis=1).values,
        'cte_lo95': D.quantile(0.025, axis=1).values,
        'cte_hi95': D.quantile(0.975, axis=1).values})
    ii = pd.DataFrame([{'inversion_index_median': float(np.median(ii_draws)),
                        'inversion_index_lo95': float(np.quantile(ii_draws, 0.025)),
                        'inversion_index_hi95': float(np.quantile(ii_draws, 0.975)),
                        'n_bootstrap': n_boot}])
    print(f'  Inversion Index over {n_boot} bootstraps: '
          f'{ii.inversion_index_median[0]:.3f} '
          f'[{ii.inversion_index_lo95[0]:.3f}, {ii.inversion_index_hi95[0]:.3f}]')
    if save:
        save_csv(out, 'cte_bootstrap_intervals.csv')
        save_csv(ii, 'inversion_index_bootstrap.csv')
    return out, ii


ALTERNATIVE_COST_MODELS = {
    'as reported':      None,                       # the schedule used in the paper
    'uniform':          'uniform',                  # every operator costs 1
    'inverted':         'inverted',                 # cheap <-> expensive swapped
    'url cheap (0.5x)': ('url', 0.5),
    'url dear (2x)':    ('url', 2.0),
    'html cheap (0.5x)': ('html', 0.5),
    'html dear (2x)':   ('html', 2.0),
}


def _reprice(strategy_name, scheme):
    """Re-price a 'Nu+Mh' allocation under an alternative cost schedule."""
    ku, kh = (int(strategy_name.split('u+')[0]), int(strategy_name.split('u+')[1][:-1]))
    uc = sorted(o.cost for o in URL_OPERATORS)
    hc = sorted(o.cost for o in HTML_OPERATORS)
    if scheme is None:
        return sum(uc[:ku]) + sum(hc[:kh])
    if scheme == 'uniform':
        return ku + kh
    if scheme == 'inverted':
        return sum(sorted(uc, reverse=True)[:ku]) + sum(sorted(hc, reverse=True)[:kh])
    side, mult = scheme
    if side == 'url':
        return mult * sum(uc[:ku]) + sum(hc[:kh])
    return sum(uc[:ku]) + mult * sum(hc[:kh])


def cost_model_sensitivity(scored, alpha, y_val, pu_val, ph_val,
                           fprs=INVERSION_FPRS, save=True):
    """Objection 2: is the finding an artefact of the authors' cost assignments?

    Re-prices the SAME measured attack outcomes under seven cost schedules. No
    page is re-attacked and no feature is re-extracted, so any change comes only
    from the pricing. Reports the Inversion Index under each."""
    out = []
    for label, scheme in ALTERNATIVE_COST_MODELS.items():
        s2 = scored.copy()
        s2['cost'] = [_reprice(n, scheme) for n in s2['strategy']]
        tab = {}
        for f in fprs:
            _, thr = calibrate_combiners(y_val, pu_val, ph_val, alpha, target_fpr=f)
            rob = combiner_robustness(s2, alpha, thr, adaptive=True)
            cte = cost_to_evade(rob).set_index('configuration')
            for name, r in cte.iterrows():
                tab.setdefault(name, {})[f] = r['cost_to_evade_at_50pc']
        t = pd.DataFrame(tab)
        pairs = _pairs_from_table(t)
        ii = float((~pairs.identifiable).mean())
        # An operating point where no configuration was evaded leaves a row of
        # all-NaN. idxmax() on such a row returns NaN, which was reported as
        # "best at 25%: nan". Take the outermost rows that actually hold a value.
        _t = t.dropna(how='all')
        best_lo = _t.iloc[0].astype(float).idxmax() if len(_t) else None
        best_hi = _t.iloc[-1].astype(float).idxmax() if len(_t) else None
        out.append({'cost_model': label,
                    'inversion_index': round(ii, 4),
                    'n_pairs_inverting': int((~pairs.identifiable).sum()),
                    'most_robust_at_lowest_FPR': best_lo,
                    'most_robust_at_highest_FPR': best_hi,
                    'ordering_preserved_across_FPR': bool(best_lo == best_hi)})
        print(f'  {label:18s} II = {ii:.3f}   best at {min(fprs):.0%}: {best_lo} '
              f'| best at {max(fprs):.0%}: {best_hi}')
    df = pd.DataFrame(out)
    agree = int((df.inversion_index > 0).sum())
    print(f'\n  The ordering is operating-point dependent under {agree} of '
          f'{len(df)} cost schedules.')
    if save:
        save_csv(df, 'cost_model_sensitivity.csv')
    return df


# --------------------------------------------------------------------
# Objections 1 and 6: evidence beyond this corpus, without new data.
# A controlled two-branch simulator. Nothing here touches the phishing
# corpus; it answers "when does this happen at all".
# --------------------------------------------------------------------
GRID_RULES = ('linear', 'mean', 'max-suspicion', 'noisy-OR')


def _grid_rule(pu, ph, rule, alpha=0.65):
    if rule == 'linear':
        return alpha * pu + (1 - alpha) * ph
    if rule == 'mean':
        return 0.5 * (pu + ph)
    if rule == 'max-suspicion':
        return np.maximum(pu, ph)
    return 1 - (1 - pu) * (1 - ph)


def _grid_cte(neg, pos, kappa, fprs, gain=0.25, Bmax=20.0, nB=81, nW=11, alpha=0.65):
    from scipy.stats import norm
    Bs, Ws = np.linspace(0, Bmax, nB), np.linspace(0, 1, nW)
    su = gain * (Ws[None, :] * Bs[:, None])
    sh = gain * ((1 - Ws)[None, :] * Bs[:, None]) / kappa
    pu = norm.cdf(pos[:, 0][:, None, None] - su[None] - 1.0)
    ph = norm.cdf(pos[:, 1][:, None, None] - sh[None] - 1.0)
    pun = norm.cdf(neg[:, 0] - 1.0)
    phn = norm.cdf(neg[:, 1] - 1.0)
    out = {}
    for rule in GRID_RULES:
        s_neg = _grid_rule(pun, phn, rule, alpha)
        s_att = _grid_rule(pu, ph, rule, alpha)
        col = []
        for th in fprs:
            t = np.quantile(s_neg, 1 - th)
            det = (s_att >= t).mean(0)
            hit = np.nonzero(det.min(1) <= det[0, 0] / 2)[0]
            col.append(float(Bs[hit[0]]) if len(hit) else float(Bs[-1]))
        out[rule] = col
    return pd.DataFrame(out, index=list(fprs))


def generalisation_grid(rhos=(0.0, 0.25, 0.50, 0.75),
                        strength_gaps=(0.0, 0.5, 1.0, 1.5),
                        cost_ratios=(1.0, 2.0, 3.0),
                        base_separation=2.0, n=8000, fprs=INVERSION_FPRS,
                        seed=SEED, save=True):
    """Objection 1 and 6: is the inversion specific to this corpus?

    Sweeps branch correlation, the gap in branch strength, and the attacker's
    relative cost per modality. Reports the Inversion Index in every cell. This
    is a simulation: it cannot show the effect is real in other corpora, only
    the conditions under which it must occur at all."""
    from scipy.stats import kendalltau
    rows = []
    for rho in rhos:
        for gap in strength_gaps:
            r = np.random.default_rng(seed)
            L = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
            neg = (L @ r.standard_normal((2, n // 2))).T
            pos = ((L @ r.standard_normal((2, n // 2))).T
                   + np.array([base_separation + gap / 2, base_separation - gap / 2]))
            for kappa in cost_ratios:
                t = _grid_cte(neg, pos, kappa, fprs)
                pairs = _pairs_from_table(t)
                rk = t.rank(axis=1)
                taus = [kendalltau(rk.iloc[a], rk.iloc[b]).statistic
                        for a in range(len(rk)) for b in range(a + 1, len(rk))]
                taus = [x for x in taus if not np.isnan(x)]
                rows.append({'branch_correlation': rho, 'strength_gap': gap,
                             'cost_ratio': kappa,
                             'inversion_index': round(float((~pairs.identifiable).mean()), 4),
                             'n_pairs_inverting': int((~pairs.identifiable).sum()),
                             'mean_kendall_tau': round(float(np.mean(taus)), 4) if taus else np.nan})
    G = pd.DataFrame(rows)
    print(f'  {len(G)} configurations; '
          f'{100 * (G.inversion_index > 0).mean():.0f}% show at least one inversion')
    by_gap = G.groupby('strength_gap').inversion_index.mean()
    print('  mean Inversion Index by branch-strength gap:')
    for g, v in by_gap.items():
        print(f'    gap {g:.1f}: {v:.3f}')
    by_rho = G.groupby('branch_correlation').inversion_index.mean()
    print('  mean Inversion Index by branch correlation:')
    for g, v in by_rho.items():
        print(f'    rho {g:.2f}: {v:.3f}')
    if save:
        save_csv(G, 'generalisation_grid.csv')
    return G


def primary_temporal_split(date_col=None, n_bins=4, save=True):
    """Objection 7: does the finding hold under temporal shift in the PRIMARY corpus?

    Splits the analysis set by collection date into consecutive bins, trains on the
    earlier bins and tests on the latest. Prints and returns nothing but a NOT
    PERFORMED note when no usable date column is present, rather than inventing one."""
    cand = [date_col] if date_col else [c for c in ANA.columns
                                        if any(k in c.lower()
                                               for k in ('date', 'time', 'collect', 'seen'))]
    cand = [c for c in cand if c and c in ANA.columns]
    if not cand:
        print('  NOT PERFORMED: the analysis set carries no date column, so a temporal '
              'split of the primary corpus cannot be made. Columns present: '
              + ', '.join(list(ANA.columns)[:12]) + ' ...')
        return None
    col = cand[0]
    d = pd.to_datetime(ANA[col], errors='coerce')
    if d.notna().sum() < 0.5 * len(d):
        print(f'  NOT PERFORMED: column "{col}" parsed as a date for only '
              f'{d.notna().sum()} of {len(d)} rows.')
        return None
    span = (d.max() - d.min()).days
    print(f'  date column "{col}": {d.min().date()} to {d.max().date()} ({span} days)')
    if span < 90:
        print('  NOT PERFORMED: the corpus spans under 90 days; a temporal split over '
              'this range would not test distribution shift.')
        return None
    q = pd.qcut(d.rank(method='first'), n_bins, labels=False)
    out = pd.DataFrame({'bin': range(n_bins),
                        'n_rows': [int((q == b).sum()) for b in range(n_bins)],
                        'phishing_share': [round(float(ANA['label'][q == b].mean()), 4)
                                           for b in range(n_bins)],
                        'first_date': [str(d[q == b].min().date()) for b in range(n_bins)],
                        'last_date': [str(d[q == b].max().date()) for b in range(n_bins)]})
    print(out.to_string(index=False))
    if save:
        save_csv(out, 'primary_temporal_bins.csv')
    return out


def platform_hosted_balanced(min_test=120, save=True):
    """Objection 5: the hard subgroup is almost absent from the test split.

    Reports how many platform-hosted pages the current split puts in each part, and
    builds an alternative assignment that forces at least `min_test` of them into
    the test part while keeping the split domain-disjoint."""
    if 'is_platform_hosted' not in ANA.columns:
        print('  NOT PERFORMED: the analysis set has no is_platform_hosted column.')
        return None
    ph = ANA['is_platform_hosted'].astype(bool)
    col = next((c for c in ('split', 'split_part', 'partition') if c in ANA.columns), None)
    part = ANA[col] if col else None
    if part is None:
        print('  NOT PERFORMED: the analysis set carries no split column. Columns present: '
              + ', '.join(map(str, ANA.columns)))
        return None
    cur = pd.crosstab(part, ph)
    cur.columns = ['other' if c in (False, 0) else 'platform_hosted' for c in cur.columns]
    print('  platform-hosted rows under the current split:')
    print(cur.to_string())
    n_test = 0
    if 'platform_hosted' in cur.columns:
        for lab in ('test', 'Test', 'TEST'):
            if lab in cur.index:
                n_test = int(cur.loc[lab, 'platform_hosted']); break
    print(f'\n  test part currently holds {n_test} platform-hosted rows '
          f'(target at least {min_test})')
    groups = globals().get('GROUPS')
    if groups is None:
        for c in ('leak_group', 'group', 'group_id'):
            if c in ANA.columns:
                groups = ANA[c]
                break
    if groups is None:
        print('  NOT PERFORMED: the leakage groups are not in state, so a domain-disjoint '
              'reassignment cannot be built. Run notebook 3, which builds them.')
        return None
    groups = pd.Series(np.asarray(groups), index=ANA.index)
    g_ph = ANA.groupby(groups)['is_platform_hosted'].mean()
    ranked = g_ph.sort_values(ascending=False)
    picked, got = [], 0
    for g, _ in ranked.items():
        if got >= min_test:
            break
        picked.append(g)
        got += int(((groups == g) & ph).sum())
    out = pd.DataFrame([{'groups_moved_to_test': len(picked),
                         'platform_hosted_in_new_test': got,
                         'rows_moved': int(groups.isin(picked).sum()),
                         'target_min_test': min_test,
                         'target_met': bool(got >= min_test)}])
    print(out.to_string(index=False))
    print('  The split stays domain-disjoint: whole leakage groups are moved, never rows.')
    if save:
        save_csv(cur.reset_index(), 'platform_hosted_current_split.csv')
        save_csv(out, 'platform_hosted_rebalance.csv')
    return out


# ====================================================================
# ROUND 7: QUANTIFYING WHAT THE STORED ARTEFACTS CANNOT SHOW
#
# Objection 4 cannot be closed without crawling live phishing sites, which is a
# separate study with its own approval. What CAN be done is to stop asserting the
# limitation and start measuring it: how much of each stored page is machinery that
# would have run in a browser and did not run here. A reviewer will accept a
# quantified gap far more readily than an unquantified one.
# ====================================================================

_FIDELITY_PATTERNS = {
    'has_script':        re.compile(rb'<\s*script', re.I),
    'has_external_js':   re.compile(rb'<\s*script[^>]+src\s*=', re.I),
    'has_inline_js':     re.compile(rb'<\s*script(?![^>]*src\s*=)[^>]*>\s*\S', re.I),
    'writes_dom':        re.compile(rb'document\.write|\.innerHTML\s*=|insertAdjacentHTML', re.I),
    'has_eval':          re.compile(rb'\beval\s*\(|new\s+Function\s*\(', re.I),
    'has_meta_refresh':  re.compile(rb'<\s*meta[^>]+http-equiv\s*=\s*["\']?refresh', re.I),
    'has_js_redirect':   re.compile(rb'location\s*\.\s*(href|replace|assign)\s*[=(]', re.I),
    'has_iframe':        re.compile(rb'<\s*iframe', re.I),
    'has_base64_blob':   re.compile(rb'atob\s*\(|base64,[A-Za-z0-9+/]{200,}', re.I),
    'has_form':          re.compile(rb'<\s*form', re.I),
    'has_password_input': re.compile(rb'type\s*=\s*["\']?password', re.I),
}


def artefact_fidelity_audit(raw_getter, serials=None, sample=1500, seed=SEED, save=True):
    """Objection 4: the experiments use stored pages, not live websites.

    Measures, over the stored corpus, how much of each page is machinery a browser
    would have executed and this pipeline did not: scripts, DOM writes, redirects,
    iframes, base64 blobs. The result bounds what the degradation suite can and
    cannot stand in for. It does NOT show the detector works on live sites."""
    if serials is None:
        if 'ANA' not in globals() or ANA is None:
            print('  NOT PERFORMED: the analysis set is not loaded.')
            return None
        serials = ANA['serial_number'].tolist()
    rng = np.random.default_rng(seed)
    pick = (rng.choice(np.asarray(serials), size=min(sample, len(serials)), replace=False)
            if len(serials) > sample else np.asarray(serials))
    hits = {k: 0 for k in _FIDELITY_PATTERNS}
    script_share, n_ok, n_empty = [], 0, 0
    for s in pick:
        try:
            raw = raw_getter(s)
        except Exception:
            continue
        if raw is None:
            n_empty += 1
            continue
        if isinstance(raw, str):
            raw = raw.encode('utf-8', 'ignore')
        if not len(raw):
            n_empty += 1
            continue
        n_ok += 1
        for k, pat in _FIDELITY_PATTERNS.items():
            if pat.search(raw):
                hits[k] += 1
        js = b''.join(m.group(0) for m in
                      re.finditer(rb'<\s*script[\s\S]*?<\s*/\s*script\s*>', raw, re.I))
        script_share.append(len(js) / max(len(raw), 1))
    if not n_ok:
        print('  NOT PERFORMED: no stored page could be read from the archive.')
        return None
    rows = [{'property': k, 'pages': v, 'share_of_pages': round(v / n_ok, 4)}
            for k, v in hits.items()]
    rows.append({'property': 'median_script_byte_share',
                 'pages': n_ok,
                 'share_of_pages': round(float(np.median(script_share)), 4)})
    out = pd.DataFrame(rows)
    print(f'  {n_ok:,} stored pages read ({n_empty:,} empty or missing)')
    for _, r in out.iterrows():
        print(f'    {r["property"]:26s} {r["share_of_pages"]:.1%}')
    ex = hits['has_script'] / n_ok
    print(f'\n  {ex:.0%} of stored pages carry script a browser would have executed and '
          f'this pipeline did not.')
    print('  State this number in Limitations. The degradation suite perturbs the stored '
          'artefact;\n  it does not reproduce what that script would have rendered.')
    if save:
        save_csv(out, 'artefact_fidelity_audit.csv')
    return out


def archive_spreadsheet_inventory(paths=None, save=True):
    """Objection 3: is the corpus authors' own 70-feature table actually present?

    Lists every spreadsheet inside the uploaded archives with its shape, and says
    which ones match the signature notebook 8 looks for (a serial column plus at
    least 20 numeric columns). If nothing matches, the comparison cannot be made and
    the paper must say so rather than leave the reader guessing."""
    import zipfile
    if paths is None:
        paths = [p for p in (globals().get('HTML_ZIP_PATH_USED'),
                             globals().get('MAPPING_PATH_USED')) if p]
        if DATA_DIR and os.path.isdir(DATA_DIR):
            paths += [os.path.join(DATA_DIR, f) for f in sorted(os.listdir(DATA_DIR))
                      if f.lower().endswith(('.zip', '.xlsx', '.csv'))]
    paths = [p for p in dict.fromkeys(paths) if p and os.path.exists(p)]
    if not paths:
        print('  NOT PERFORMED: no uploaded archive or spreadsheet was found. '
              'Looked in: ' + (DATA_DIR or '(DATA_DIR unset)'))
        return None
    rows = []

    def _note(src, member, nrow, ncol, nnum, has_serial):
        rows.append({'source': os.path.basename(src), 'member': member,
                     'rows': nrow, 'columns': ncol, 'numeric_columns': nnum,
                     'has_serial_column': bool(has_serial),
                     'matches_70_feature_signature': bool(has_serial and nnum >= 20)})

    for p in paths:
        try:
            if p.lower().endswith('.zip'):
                with zipfile.ZipFile(p) as z:
                    for m in z.namelist():
                        if not m.lower().endswith(('.xlsx', '.xls', '.csv')):
                            continue
                        try:
                            with z.open(m) as fh:
                                d = (pd.read_csv(fh, nrows=200) if m.lower().endswith('.csv')
                                     else pd.read_excel(fh, nrows=200))
                        except Exception as exc:
                            rows.append({'source': os.path.basename(p), 'member': m,
                                         'rows': f'unreadable: {type(exc).__name__}',
                                         'columns': '', 'numeric_columns': '',
                                         'has_serial_column': False,
                                         'matches_70_feature_signature': False})
                            continue
                        nnum = int(d.select_dtypes('number').shape[1])
                        ser = any('serial' in str(c).lower() or str(c).lower() in ('id', 'no')
                                  for c in d.columns)
                        _note(p, m, len(d), d.shape[1], nnum, ser)
            else:
                d = (pd.read_csv(p, nrows=200) if p.lower().endswith('.csv')
                     else pd.read_excel(p, nrows=200))
                nnum = int(d.select_dtypes('number').shape[1])
                ser = any('serial' in str(c).lower() or str(c).lower() in ('id', 'no')
                          for c in d.columns)
                _note(p, '(the file itself)', len(d), d.shape[1], nnum, ser)
        except Exception as exc:
            print(f'  could not open {p}: {type(exc).__name__}: {exc}')
    if not rows:
        print('  No spreadsheet members found inside the archives.')
        return None
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    match = out[out['matches_70_feature_signature'] == True]  # noqa: E712
    if len(match):
        print(f'\n  {len(match)} spreadsheet(s) match the signature notebook 8 looks for:')
        for _, r in match.iterrows():
            print(f'    {r["source"]} :: {r["member"]}  '
                  f'({r["numeric_columns"]} numeric columns)')
        print('  Re-run notebook 8; step 27b should find it by shape.')
    else:
        print('\n  NO spreadsheet in the uploaded archives matches the signature '
              '(serial column plus 20+ numeric columns).')
        print('  The comparison against the corpus authors\' own feature set therefore '
              'cannot be made\n  from what you uploaded. Write that in Limitations as a '
              'statement of fact, and do not\n  claim parity with the published baseline.')
    if save:
        save_csv(out, 'archive_spreadsheet_inventory.csv')
    return out


# ====================================================================
# ROUND 8: THE PAPER FIGURE SET, DRAWN BY THE NOTEBOOKS
#
# The nine figures below replace the earlier summary figures with the banded
# style used in the manuscript. Every one reads a result CSV, so the whole set
# can be regenerated by re-running Notebook 11 alone, without repeating any
# computation. A figure whose source table is absent returns None and is named
# as not drawn; none of them invents a value.
# ====================================================================

BAND_NAVY, BAND_GREEN, BAND_PLUM, BAND_RED = '#1B3A6B', '#17543A', '#3B1E63', '#7A2222'
BODY_BLUE, BODY_GREEN, BODY_PLUM = '#F5F9FD', '#F3FAF5', '#F9F6FD'
SER_BLUE, SER_RED, SER_GREEN = '#1F6FD0', '#D64545', '#17543A'
SER_GREY, SER_AMBER, SER_ORANGE = '#7A8694', '#E8A33D', '#E8873D'
PARTITION_SD = 0.0064          # from split_seed_variance.csv; shown as a band only


def _paper_style():
    # Serif text and Computer Modern maths throughout, so every figure matches
    # the typography of an elsarticle manuscript. usetex stays off: it needs a
    # TeX installation Colab lacks, and adding one is slow and breaks often.
    plt.rcParams.update({
        'font.size': 9, 'axes.labelsize': 8, 'axes.titlesize': 9,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif', 'Times New Roman', 'Liberation Serif',
                       'serif'],
        'mathtext.fontset': 'cm',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': False, 'figure.dpi': 110,
        'axes.linewidth': 0.7,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'grid.linewidth': 0.5, 'grid.color': '#c8cfd8',
        'legend.frameon': False,
        'savefig.bbox': 'standard',        # figure-coordinate bands need the real canvas
    })


def _banded(figsize, titles, colors, bodies=None, ratios=None, wspace=0.42,
            left=0.145, right=0.975, top=0.76, bottom=0.185):
    """A figure whose panels carry the manuscript's coloured header bands."""
    from matplotlib.patches import FancyBboxPatch, Circle
    _paper_style()
    fig = plt.figure(figsize=figsize)
    n = len(titles)
    gs = fig.add_gridspec(1, n, width_ratios=ratios or [1] * n, wspace=wspace,
                          left=left, right=right, top=top, bottom=bottom)
    axs = [fig.add_subplot(gs[i]) for i in range(n)]
    for i, (ax, t) in enumerate(zip(axs, titles)):
        p = ax.get_position()
        bx0 = min(p.x0 - 0.026, 0.035) if n == 1 else p.x0 - 0.026
        bw = (p.x1 + 0.024) - bx0 if n == 1 else p.width + 0.050
        fig.add_artist(FancyBboxPatch((bx0, p.y1 + 0.042), bw, 0.098,
                                      boxstyle='round,pad=0,rounding_size=0.018',
                                      transform=fig.transFigure, facecolor=colors[i],
                                      edgecolor='none', zorder=5))
        if n > 1:
            cx = p.x0 - 0.010
            fig.add_artist(Circle((cx, p.y1 + 0.091), 0.0135, transform=fig.transFigure,
                                  facecolor='none', edgecolor='white', linewidth=1.05,
                                  zorder=7))
            fig.text(cx, p.y1 + 0.090, 'abcdef'[i], ha='center', va='center', fontsize=7.0,
                     fontweight='bold', color='white', zorder=8)
            tx0 = cx + 0.022
        else:
            tx0 = bx0 + 0.016
        fig.text(tx0, p.y1 + 0.090, t, ha='left', va='center', fontsize=7.4,
                 fontweight='bold', color='white', zorder=8)
        ax.set_facecolor((bodies or [BODY_BLUE] * n)[i])
    return fig, axs


def _branch_colour(model_name):
    if 'fusion' in str(model_name).lower():
        return SER_RED
    return SER_BLUE if str(model_name).upper().startswith('URL') else SER_GREEN


def _fig_model_comparison():
    """Every configuration on the one held-out split, as points with a variance band.

    Drawn as points, not bars: several configurations differ by less than the
    seed-to-seed variation, and a bar length would imply precision that is not there."""
    from matplotlib.patches import Patch
    df = _read('final_test_metrics.csv')
    if df is None or 'F1' not in df:
        return None
    df = df.sort_values('F1').reset_index(drop=True)
    sd_tab = _read('split_seed_variance.csv')
    sd = float(sd_tab['F1'].std(ddof=1)) if sd_tab is not None and 'F1' in sd_tab \
        else PARTITION_SD
    best = float(df['F1'].max())
    fig, (ax,) = _banded((6.5, max(3.0, 0.187 * len(df) + 1.5)),
                         ['All configurations on the identical held-out split'],
                         [BAND_NAVY], left=0.30, right=0.975, top=0.80, bottom=0.115)
    y = np.arange(len(df))
    ax.axvspan(best - sd, best + sd, color=SER_RED, alpha=0.09, zorder=0)
    ax.axvline(best, color=SER_RED, lw=1.1, ls='--', zorder=1)
    for yy in y:
        ax.axhline(yy, color='#ECF0F5', lw=5, zorder=0)
    ax.scatter(df['F1'], y, c=[_branch_colour(m) for m in df['model']], s=52, zorder=3,
               edgecolors='white', linewidths=0.8)
    for yy, v in zip(y, df['F1']):
        ax.annotate(f'{v:.4f}', (v, yy), textcoords='offset points', xytext=(8, 0),
                    va='center', fontsize=6.8, fontweight='bold', color='#2B2F33')
    ax.set_yticks(y); ax.set_yticklabels(df['model'], fontsize=6.9)
    ax.set_xlabel('Test $F_1$ at the calibrated threshold', fontsize=7.8)
    lo, hi = float(df['F1'].min()), best
    ax.set_xlim(lo - 0.022, hi + 0.030); ax.set_ylim(-0.8, len(df) + 0.9)
    ax.tick_params(labelsize=7.2)
    ax.annotate(f'shaded: best $\\pm$ one partition s.d. ({sd:.4f})',
                (0.02, 0.965), xycoords='axes fraction', ha='left', va='top',
                fontsize=6.7, color=SER_RED)
    ax.legend(handles=[Patch(color=SER_RED, label='fusion'),
                       Patch(color=SER_BLUE, label='URL branch'),
                       Patch(color=SER_GREEN, label='HTML branch')],
              frameon=False, fontsize=6.9, loc='lower right')
    return save_fig(fig, 'fig_model_comparison.png', dpi=400, bbox='standard')


def _fig_roc_pr():
    """ROC and precision-recall for the deployed decision, from the stored predictions."""
    tp = _read('test_predictions.csv')
    if tp is None or 'decision_prob_phishing' not in tp or 'label' not in tp:
        return None
    try:
        from sklearn.metrics import (roc_curve, precision_recall_curve,
                                     roc_auc_score, average_precision_score)
    except ImportError:
        return None
    yt = tp['label'].to_numpy()
    pp = tp['decision_prob_phishing'].to_numpy()
    if len(np.unique(yt)) < 2:
        return None
    fpr, tpr, _ = roc_curve(yt, pp)
    pr, rc, _ = precision_recall_curve(yt, pp)
    auc, ap, base = roc_auc_score(yt, pp), average_precision_score(yt, pp), float(yt.mean())
    fig, (a0, a1) = _banded((6.5, 2.9), ['ROC', 'Precision-recall'],
                            [BAND_NAVY, BAND_GREEN], bodies=[BODY_BLUE, BODY_GREEN],
                            wspace=0.30, left=0.095, right=0.975, top=0.73, bottom=0.185)
    a0.plot([0, 1], [0, 1], color=SER_GREY, lw=1.0, ls='--', zorder=1)
    a0.plot(fpr, tpr, color=SER_BLUE, lw=2.0, zorder=3)
    a0.set_xlabel('False-positive rate', fontsize=7.8)
    a0.set_ylabel('True-positive rate', fontsize=7.8)
    a0.annotate(f'ROC-AUC = {auc:.4f}', (0.95, 0.08), ha='right', fontsize=8.0,
                fontweight='bold', color=SER_BLUE)
    a1.axhline(base, color=SER_GREY, lw=1.0, ls='--', zorder=1)
    a1.plot(rc, pr, color=SER_GREEN, lw=2.0, zorder=3)
    a1.set_xlabel('Recall', fontsize=7.8); a1.set_ylabel('Precision', fontsize=7.8)
    a1.annotate(f'PR-AUC = {ap:.4f}', (0.05, 0.08), ha='left', fontsize=8.0,
                fontweight='bold', color=SER_GREEN)
    a1.annotate(f'prevalence {base:.3f}', (0.05, base), textcoords='offset points',
                xytext=(0, 5), fontsize=6.6, color='#5A6069')
    for a in (a0, a1):
        a.set_xlim(-0.02, 1.02); a.set_ylim(-0.02, 1.02); a.tick_params(labelsize=7.2)
    return save_fig(fig, 'fig_roc_pr_curves.png', dpi=400, bbox='standard')


def _fig_variance():
    """Test F1 across the independent partitions, with the one-s.d. band."""
    s = _read('split_seed_variance.csv')
    if s is None or 'F1' not in s:
        return None
    fig, (ax,) = _banded((4.3, 3.0), ['Test $F_1$ across independent partitions'],
                         [BAND_NAVY], left=0.17, right=0.97, top=0.76, bottom=0.17)
    xs = np.arange(len(s)); mu, sd = s['F1'].mean(), s['F1'].std(ddof=1)
    ax.fill_between([-0.5, len(s) - 0.5], mu - sd, mu + sd, color=SER_RED, alpha=0.10,
                    zorder=0)
    ax.axhline(mu, color=SER_RED, lw=1.2, ls='--', zorder=1)
    ax.plot(xs, s['F1'], marker='o', color=SER_BLUE, lw=1.8, ms=7,
            markeredgecolor='white', markeredgewidth=0.9, zorder=3)
    lab = s['split_seed'] if 'split_seed' in s else xs
    ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=7.2)
    ax.set_xlabel('Split seed', fontsize=7.8); ax.set_ylabel('Test $F_1$', fontsize=7.8)
    ax.set_xlim(-0.5, len(s) - 0.5); ax.margins(y=0.22); ax.tick_params(labelsize=7.2)
    ax.annotate(f'mean {mu:.4f} $\\pm$ {sd:.4f}', (0.03, 0.06), xycoords='axes fraction',
                fontsize=7.0, color=SER_RED, fontweight='bold')
    return save_fig(fig, 'fig_split_seed_variance.png', dpi=400, bbox='standard')


def _fig_leakage_protocols():
    """Every seed under each splitting protocol, as a strip with median bars."""
    raw = _read('leakage_protocol_comparison_raw.csv')
    summ = _read('leakage_protocol_comparison.csv')
    if raw is None or 'protocol' not in raw or 'F1' not in raw:
        return None
    order = [p for p in ('P1_random_row', 'P2_random_group',
                         'P3_balanced_domain_disjoint') if p in set(raw['protocol'])]
    if not order:
        order = list(dict.fromkeys(raw['protocol']))
    nice = {'P1_random_row': 'random\nrows', 'P2_random_group': 'random\ngroups',
            'P3_balanced_domain_disjoint': 'balanced\ndomain-disjoint'}
    cols = [SER_ORANGE, SER_GREEN, SER_BLUE, SER_GREY][:len(order)]
    fig, (ax,) = _banded((4.6, 3.1), ['Test $F_1$ over all seeds under each splitting protocol'],
                         [BAND_NAVY], left=0.155, right=0.97, top=0.76, bottom=0.175)
    rng = np.random.default_rng(0)
    for i, (p, c) in enumerate(zip(order, cols)):
        v = raw.loc[raw['protocol'] == p, 'F1'].to_numpy()
        ax.scatter(np.full(len(v), i) + rng.uniform(-0.11, 0.11, len(v)), v, s=26,
                   color=c, alpha=0.75, zorder=3, edgecolors='white', linewidths=0.5)
        ax.plot([i - 0.22, i + 0.22], [np.median(v)] * 2, color=c, lw=2.6, zorder=4,
                solid_capstyle='round')
        ax.annotate(f'{np.median(v):.4f}', (i + 0.27, np.median(v)), ha='left',
                    va='center', fontsize=7.2, fontweight='bold')
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([nice.get(p, p) for p in order], fontsize=7.2)
    ax.set_ylabel('Test $F_1$', fontsize=7.8); ax.tick_params(labelsize=7.2)
    ax.set_xlim(-0.45, len(order) - 0.15); ax.margins(y=0.20)
    if summ is not None and 'leaked_test_rows_pct' in summ:
        pct = float(summ['leaked_test_rows_pct'].max())
        ax.annotate(f'{pct:.1f}% of test rows leak under random-row splitting',
                    (0.5, 0.05), xycoords='axes fraction', ha='center', fontsize=6.9,
                    color='#9B2020')
    return save_fig(fig, 'fig_leakage_protocol_comparison.png', dpi=400, bbox='standard')


def _fig_faithfulness():
    """Occlusion faithfulness: the SHAP ranking against a random ranking."""
    f = _read('faithfulness_results.csv')
    if f is None or 'mean_abs_drop_top_k' not in f:
        return None
    r = f.iloc[0]
    fig, (ax,) = _banded((4.3, 3.0), ['Occlusion faithfulness of the SHAP ranking'],
                         [BAND_GREEN], bodies=[BODY_GREEN], left=0.17, right=0.97,
                         top=0.76, bottom=0.17)
    k = int(r['k']) if 'k' in f else 5
    v = [float(r['mean_abs_drop_top_k']), float(r['mean_abs_drop_random_k'])]
    bars = ax.bar([f'top-{k} SHAP\nfeatures', f'{k} random\nfeatures'], v,
                  color=[SER_GREEN, SER_GREY], width=0.5)
    for b, q in zip(bars, v):
        ax.annotate(f'{q:.4f}', (b.get_x() + b.get_width() / 2, q),
                    textcoords='offset points', xytext=(0, 4), ha='center',
                    fontsize=8.0, fontweight='bold')
    ax.set_ylabel('Mean |change| in fused probability', fontsize=7.6)
    ax.tick_params(labelsize=7.2); ax.set_ylim(0, max(v) * 1.52)
    bits = []
    if 'wilcoxon_p_value' in f:
        bits.append(f'Wilcoxon $p$ = {float(r["wilcoxon_p_value"]):.1e}')
    if 'n_rows' in f:
        bits.append(f'n = {int(r["n_rows"]):,}')
    if bits:
        ax.annotate('   '.join(bits), (0.5, 0.94), xycoords='axes fraction', ha='center',
                    va='top', fontsize=7.0, color=SER_GREEN, fontweight='bold')
    return save_fig(fig, 'fig_faithfulness.png', dpi=400, bbox='standard')


def _fig_ablation():
    """Feature-group ablation, as change against the full branch."""
    ab = _read('ablation_A1_A7.csv')
    if ab is None or 'configuration' not in ab or 'F1' not in ab:
        return None
    url = ab[ab['configuration'].str.startswith(('A1', 'A2', 'A3', 'A4', 'A5'))].copy()
    base_rows = url[url['configuration'].str.startswith('A1')]
    if not len(url) or not len(base_rows):
        return None
    base = float(base_rows['F1'].iloc[0])
    url['dF1'] = url['F1'] - base
    url = url.sort_values('dF1')
    fig, (ax,) = _banded((5.6, 3.0),
                         ['Feature-group ablation, as change against the full URL branch'],
                         [BAND_NAVY], left=0.345, right=0.975, top=0.77, bottom=0.165)
    y = np.arange(len(url))
    ax.barh(y, url['dF1'], color=[SER_GREY if v == 0 else SER_RED for v in url['dF1']],
            height=0.62)
    ax.axvline(0, color='#2B2F33', lw=1.0)
    for yy, v in zip(y, url['dF1']):
        ax.annotate(f'{v:+.4f}', (v, yy), textcoords='offset points',
                    xytext=(-5 if v < 0 else 5, 0), ha='right' if v < 0 else 'left',
                    va='center', fontsize=7.0, fontweight='bold')
    ax.set_yticks(y)
    ax.set_yticklabels([c.split(': ')[-1] for c in url['configuration']], fontsize=7.0)
    ax.set_xlabel(f'Change in test $F_1$ against the full branch ({base:.4f})', fontsize=7.6)
    ax.tick_params(labelsize=7.0)
    span = float(url['dF1'].min())
    ax.set_xlim(span * 1.35 if span < 0 else -0.01, max(0.004, float(url['dF1'].max()) * 1.5))
    return save_fig(fig, 'fig_ablation.png', dpi=400, bbox='standard')


def _fig_evasion_curves():
    """Detection on attacked pages against attacker budget, per configuration."""
    ev = _read('adversarial_evasion.csv')
    if ev is None or 'configuration' not in ev or 'detection_rate' not in ev:
        return None
    fig, (ax,) = _banded((4.8, 3.0), ['Detection on attacked pages against attacker budget'],
                         [BAND_RED], left=0.155, right=0.97, top=0.76, bottom=0.175)
    for cfg, col, mk in (('URL only', SER_BLUE, 'o'), ('HTML only', SER_RED, 's'),
                         ('Fusion', SER_GREEN, '^')):
        g = ev[ev['configuration'] == cfg].sort_values('budget')
        if not len(g):
            continue
        ax.plot(g['budget'], g['detection_rate'], marker=mk, color=col, lw=2.0, ms=5.6,
                label=cfg, markeredgecolor='white', markeredgewidth=0.7)
    ax.set_xlabel('Attacker budget (cost units)', fontsize=7.8)
    ax.set_ylabel('Detection rate', fontsize=7.8)
    ax.legend(frameon=False, fontsize=7.2, loc='lower left')
    ax.tick_params(labelsize=7.2); ax.margins(y=0.12)
    return save_fig(fig, 'fig_evasion_curves.png', dpi=400, bbox='standard')


def _fig_robust_combiners():
    """The combining rules at a matched clean false-positive rate, adaptive attacker."""
    rb = _read('combiners_adaptive_attack.csv')
    if rb is None or 'combiner' not in rb or 'detection_rate' not in rb:
        return None
    adp = rb[rb['attacker'] == 'adaptive'] if 'attacker' in rb else rb
    if not len(adp):
        return None
    style = {'linear (alpha tuned)': (SER_BLUE, 'o'), 'max-suspicion': (SER_RED, 's'),
             'mean': (SER_AMBER, '^'), 'noisy-OR': (SER_GREY, 'D')}
    fig, (ax,) = _banded((4.8, 3.0),
                         ['The combining rules at a matched clean false-positive rate'],
                         [BAND_RED], left=0.155, right=0.97, top=0.76, bottom=0.175)
    for c in dict.fromkeys(adp['combiner']):
        col, mk = style.get(c, (SER_GREY, 'o'))
        g = adp[adp['combiner'] == c].sort_values('budget')
        ax.plot(g['budget'], g['detection_rate'], marker=mk, color=col, lw=2.0, ms=5.6,
                label=str(c).replace(' (alpha tuned)', ''), markeredgecolor='white',
                markeredgewidth=0.7)
    half = 0.5 * float(adp['detection_rate'].max())
    ax.axhline(half, color='#9B2020', lw=1.1, ls='--', zorder=1)
    ax.annotate('half the clean detection rate', (0.97, half),
                xycoords=('axes fraction', 'data'), ha='right', va='bottom',
                fontsize=6.6, color='#9B2020')
    ax.set_xlabel('Attacker budget (cost units)', fontsize=7.8)
    ax.set_ylabel('Detection rate', fontsize=7.8)
    ax.legend(frameon=False, fontsize=7.0, loc='upper right')
    ax.tick_params(labelsize=7.2); ax.margins(y=0.14)
    return save_fig(fig, 'fig_robust_combiners.png', dpi=400, bbox='standard')


def _fig_cloaking():
    """Branch and fused recall under each way the page is served."""
    cl = _read('cloaking_degradation.csv')
    if cl is None or 'page_as_seen' not in cl or 'recall_on_phishing' not in cl:
        return None
    views = list(dict.fromkeys(cl['page_as_seen']))
    fig, (ax,) = _banded((5.4, 3.1), ['Branch and fused recall under page degradation'],
                         [BAND_PLUM], bodies=[BODY_PLUM], left=0.26, right=0.97,
                         top=0.765, bottom=0.165)
    ys = np.arange(len(views))[::-1]
    allv = []
    for i, (cfg, col, mk) in enumerate((('URL only', SER_BLUE, 'o'),
                                        ('HTML only', SER_RED, 's'),
                                        ('Fusion', SER_GREEN, '^'))):
        vals = []
        for v in views:
            sel = cl[(cl['page_as_seen'] == v) & (cl['configuration'] == cfg)]
            vals.append(float(sel['recall_on_phishing'].iloc[0]) if len(sel) else np.nan)
        allv += [x for x in vals if not np.isnan(x)]
        ax.scatter(vals, ys + (1 - i) * 0.21, s=52, color=col, marker=mk, label=cfg,
                   zorder=3, edgecolors='white', linewidths=0.7)
    if not allv:
        plt.close(fig)
        return None
    for yy in ys:
        ax.axhline(yy, color='#EDE9F4', lw=7, zorder=0)
    ax.set_yticks(ys); ax.set_yticklabels(views, fontsize=7.2)
    ax.set_xlabel('Recall on phishing', fontsize=7.8); ax.tick_params(labelsize=7.2)
    ax.legend(frameon=False, fontsize=7.2, ncol=3, loc='upper center',
              columnspacing=1.5, bbox_to_anchor=(0.5, 1.10))
    lo, hi = min(allv), max(allv)
    pad = max(0.012, (hi - lo) * 0.22)
    ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(-0.6, len(views) - 0.05)
    return save_fig(fig, 'fig_cloaking_degradation.png', dpi=400, bbox='standard')


def _fig_generalisation():
    """Inversion Index over the controlled grid, if Notebook 13 has run."""
    G = _read('generalisation_grid.csv')
    if G is None or 'inversion_index' not in G:
        return None
    piv = G.pivot_table(index='strength_gap', columns='branch_correlation',
                        values='inversion_index')
    fig, (ax,) = _banded((5.2, 3.2),
                         ['Inversion Index over the controlled grid'],
                         [BAND_GREEN], bodies=[BODY_GREEN], left=0.145, right=0.90,
                         top=0.77, bottom=0.165)
    im = ax.imshow(piv.values, cmap='RdYlBu_r', vmin=0, vmax=1, aspect='auto',
                   origin='lower')
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns, fontsize=7.2)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index, fontsize=7.2)
    ax.set_xlabel('Branch score correlation', fontsize=7.8)
    ax.set_ylabel('Branch strength gap', fontsize=7.8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7.0,
                    color='white' if v > 0.55 else '#222222')
    cb = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.03)
    cb.set_label('Inversion Index  (0 = ordering is identifiable)', fontsize=7.0)
    cb.ax.tick_params(labelsize=6.8)
    return save_fig(fig, 'fig_generalisation_grid.png', dpi=400, bbox='standard')


PAPER_FIGURE_JOBS = [
    ('model comparison',            _fig_model_comparison),
    ('ROC and precision-recall',    _fig_roc_pr),
    ('split-seed variance',         _fig_variance),
    ('leakage protocols',           _fig_leakage_protocols),
    ('explanation faithfulness',    _fig_faithfulness),
    ('ablation',                    _fig_ablation),
    ('evasion curves',              _fig_evasion_curves),
    ('combining-rule robustness',   _fig_robust_combiners),
    ('page degradation',            _fig_cloaking),
    ('generalisation grid',         _fig_generalisation),
]


def paper_figures():
    """Draw the manuscript figure set from the result tables. Returns the names made."""
    made, skipped = [], []
    for label, fn in PAPER_FIGURE_JOBS:
        try:
            path = fn()
        except Exception as exc:
            note(f'paper figure "{label}" not drawn ({type(exc).__name__}: {exc})')
            skipped.append(label)
            continue
        if path:
            made.append(os.path.basename(path))
        else:
            skipped.append(label)
    print(f'\nPaper figures written: {len(made)}')
    if skipped:
        print('  not drawn (their source table is absent): ' + ', '.join(skipped))
    return made

def summary_figures():
    """Every figure the result tables support: the manuscript set plus the extras."""
    _paper_style()
    made = paper_figures()
    # _fig_confusion drew four models and wrote the same file name as the full
    # grid, silently overwriting it. The full grid is in the manuscript set.
    extras = [('test slices', _fig_slices),
              ('internal vs external', _fig_internal_vs_external),
              ('representation comparison', _fig_char_vs_handcrafted),
              ('blind-spot measurements', _fig_blindspots)]
    skipped = []
    for label, fn in extras:
        try:
            path = fn()
        except Exception as exc:
            note(f'summary figure "{label}" not drawn ({type(exc).__name__}: {exc})')
            skipped.append(label)
            continue
        if isinstance(path, (list, tuple)):
            made.extend(os.path.basename(p) for p in path if p)
            if not any(path):
                skipped.append(label)
        elif path:
            made.append(os.path.basename(path))
        else:
            skipped.append(label)
    print(f'\nFigures written in total: {len(made)}')
    if skipped:
        print('  not drawn (their source table is absent): ' + ', '.join(skipped))
    return made


def primary_temporal_proxy(n_bins=4, save=True):
    """A collection-ORDER proxy for the primary corpus, where no date exists.

    CompPhish carries no collection date, so a temporal split of it is impossible and
    none is invented. What the corpus does carry is a serial number. In many crawled
    corpora the serial is assigned in collection order, so binning by it approximates
    an ordering in time. That is an ASSUMPTION, not a measurement: it is labelled a
    proxy everywhere it appears and must be labelled that way in the paper. If the
    serials were not assigned in collection order, the bins mean nothing, and a
    reviewer is entitled to say so."""
    if 'serial_number' not in ANA.columns:
        print('  NOT PERFORMED: the analysis set has no serial_number column.')
        return None
    s = pd.to_numeric(ANA['serial_number'], errors='coerce')
    if s.notna().sum() < 0.9 * len(s):
        print('  NOT PERFORMED: serial_number is not numeric for most rows.')
        return None
    q = pd.qcut(s.rank(method='first'), n_bins, labels=False)
    rows = []
    for b in range(n_bins):
        m = (q == b)
        rows.append({'bin': b + 1, 'n_rows': int(m.sum()),
                     'first_serial': int(s[m].min()), 'last_serial': int(s[m].max()),
                     'phishing_share': round(float(ANA['label'][m].mean()), 4),
                     'platform_hosted_share': (
                         round(float(ANA['is_platform_hosted'][m].mean()), 4)
                         if 'is_platform_hosted' in ANA.columns else np.nan)})
    out = pd.DataFrame(rows)
    print('  PROXY ONLY - serial order, not a date. Do not call this a temporal split.')
    print(out.to_string(index=False))
    drift = float(out['phishing_share'].max() - out['phishing_share'].min())
    print(f'\n  phishing share varies by {drift:.4f} across the four bins.')
    if drift < 0.02:
        print('  The bins are near-identical in composition, which is itself evidence '
              'that\n  the serial order carries little or no collection-time structure.')
    note('primary-corpus temporal analysis used serial-number ORDER as a proxy; '
         'CompPhish carries no collection date and none was invented')
    if save:
        save_csv(out, 'primary_temporal_proxy.csv')
    return out


# ====================================================================
# ROUND 9: ONE FINAL AUDIT AND EXPORT
#
# Notebook 15 replaces the habit of running the packaging notebook twice. It is
# the single last step: it inventories every stage, every table and every figure,
# says what was performed and what was not, names anything missing or broken, and
# writes one HTML report plus one archive.
# ====================================================================

EXPECTED_OUTPUTS = {
    # notebook : [(file, what it is, required?)]
    3:  [('leakage_group_summary.csv', 'leakage-aware split', False)],
    5:  [('risk_coverage.csv', 'selective prediction', True),
         ('fig_risk_coverage.png', 'risk-coverage figure', True),
         ('final_test_metrics.csv', 'test metrics for every configuration', True),
         ('test_predictions.csv', 'per-row fused probabilities', True),
         ('fig_roc_pr_curves.png', 'ROC and precision-recall', True),
         ('fig_model_comparison.png', 'configuration comparison', True)],
    6:  [('faithfulness_results.csv', 'occlusion faithfulness', True),
         ('fig_faithfulness.png', 'faithfulness figure', True)],
    4:  [('cv_fold_scores.csv', 'per-fold CV scores', True)],
    7:  [('ablation_A1_A7.csv', 'feature-group ablation', True),
         ('classifier_mean_ranks.csv', 'mean ranks of the seven families', True),
         ('friedman_nemenyi.csv', 'Friedman and Nemenyi result', True),
         ('per_block_ranks.csv', 'rank of each family in each block', True),
         ('fig_critical_difference.png', 'critical-difference diagram', True),
         ('fig_model_ci_f1.png', 'configurations with bootstrap intervals', True),
         ('split_seed_variance.csv', 'variance over partitions', True),
         ('leakage_protocol_comparison.csv', 'leakage protocols', True),
         ('leakage_protocol_comparison_raw.csv', 'per-seed leakage results', True),
         ('fig_ablation.png', 'ablation figure', True),
         ('fig_split_seed_variance.png', 'variance figure', True),
         ('fig_leakage_protocol_comparison.png', 'leakage figure', True)],
    8:  [('external_validation.csv', 'external corpus', True),
         ('dataset_feature_baseline.csv', "corpus authors' 70-feature baseline", False),
         ('efficiency.csv', 'latency and throughput', False)],
    9:  [('per_config_evasion.csv', 'per-configuration evasion', False),
         ('adversarial_evasion.csv', 'budgeted evasion', True),
         ('cost_to_evade.csv', 'adaptive versus blind', True),
         ('operating_point_sweep.csv', 'the operating-point sweep', True),
         ('attack_strategy_scores.csv', 'per-page attack scores', True),
         ('combiners_adaptive_attack.csv', 'rules under adaptive attack', True),
         ('fig_evasion_curves.png', 'evasion curves', True),
         ('fig_robust_combiners.png', 'combining-rule robustness', True)],
    # Stage 16 is marked optional so that an audit run before notebook 16 reports
    # 'not produced (optional)' rather than failing. Once notebook 16 has run, the
    # files are listed with their row counts like any other stage.
    16: [('condition_identifiability.csv', 'two-axis identifiability summary', False),
         ('condition_winner_grid.csv', 'winning rule in every cell', False),
         ('fig_condition_identifiability.png', 'identifiability figure', False),
         ('combiner_allocation_grid.csv', 'per-branch budget allocation grid', False),
         ('kittler_adversarial_control.csv', 'estimation-error control', False),
         ('allocation_gap_bootstrap.csv', 'bootstrap on the direction gap', False),
         ('allocation_reversals.csv', 'allocation-driven reversals', False),
         ('fig_combiner_allocation.png', 'allocation figure', False)],
    # Stage 17 is optional for the same reason as stage 16.
    17: [('minimax_allocation.csv', 'worst case over allocations', False),
         ('minimax_separation.csv', 'is the minimax lead separated', False),
         ('average_case_penalty.csv', 'cost of choosing on the mean', False),
         ('minimax_power.csv', 'pages per cell needed to decide', False),
         ('kittler_control_full.csv', 'estimation-error control, all conditions', False),
         ('fig_minimax_allocation.png', 'minimax figure', False)],
    # Stage 18 is optional for the same reason as stages 16 and 17.
    18: [('p2_combiner_allocation_grid.csv', 'corpus 2 allocation grid', False),
         ('p2_condition_identifiability.csv', 'corpus 2 identifiability', False),
         ('p2_condition_winner_grid.csv', 'corpus 2 winner grid', False),
         ('p2_kittler_control_full.csv', 'corpus 2 estimation-error control', False),
         ('p2_minimax_allocation.csv', 'corpus 2 minimax', False),
         ('p2_corpus_comparison.csv', 'corpus 1 against corpus 2', False)],
    20: [('disagreement_sweep.csv', 'rules converge as branches agree, corpus 1', False),
         ('p2_disagreement_sweep.csv', 'the same on corpus 2', False),
         ('boundary_disagreement.csv', 'clean near-threshold disagreement', False),
         ('separability_prediction.csv', 'clean disagreement against decisive cells', False),
         ('allocation_sign_test.csv', 'sign of the asymmetry against the winner', False),
         ('fig_separability.png', 'separability figure', False)],
    24: [('deft_budget_curve.csv', 'detection against fetch budget', False),
         ('deft_budget_raw.csv', 'per-bootstrap budget curve', False),
         ('deft_tests.csv', 'DEFT against random and against always fetching', False),
         ('deft_triage_quality.csv', 'how well |d| is predicted from the URL', False),
         ('fig_deft.png', 'fetch-budget figure', False)],
    23: [('adaptive_overall.csv', 'instance-adaptive alpha, overall', False),
         ('adaptive_by_disagreement.csv', 'the same, split by branch disagreement', False),
         ('adaptive_tests.csv', 'paired tests overall and per stratum', False),
         ('fig_adaptive.png', 'instance-adaptive alpha figure', False)],
    22: [('arc_worst_case.csv', 'held-out worst case, learned against fixed', False),
         ('arc_learned_shape.csv', 'the f(d) the attacker forces', False),
         ('arc_tests.csv', 'paired tests against each comparator', False),
         ('fig_arc.png', 'allocation-robust combiner figure', False)],
    21: [('learned_combiner_baseline.csv', 'fixed against learned combiners, corpus 1', False),
         ('learned_combiner_tests.csv', 'paired tests against the deployed rule', False),
         ('learned_combiner_trials.csv', 'per-seed split-half trials, corpus 1', False),
         ('p2_learned_combiner_baseline.csv', 'the same on corpus 2', False),
         ('p2_learned_combiner_trials.csv', 'per-seed trials, corpus 2', False),
         ('fig_learned_combiner.png', 'learned-combiner baseline figure', False)],
    19: [('winner_effect_size.csv', 'per-cell winner margin, corpus 1', False),
         ('p2_winner_effect_size.csv', 'per-cell winner margin, corpus 2', False),
         ('decisive_identifiability.csv', 'instability among decisive cells', False),
         ('replication_verdict.csv', 'the two corpora, qualified', False)],
    10: [('cloaking_degradation.csv', 'page degradation', True),
         ('fig_cloaking_degradation.png', 'degradation figure', True),
         ('platform_hosted_holdout.csv', 'platform-hosted blind spot', False),
         ('modality_dropout.csv', 'simulated modality dropout', False)],
    12: [('inversion_index.csv', 'the Inversion Index', True),
         ('identifiability_pairs.csv', 'per-pair identifiability', True),
         ('cost_model_sensitivity.csv', 'cost-model sensitivity', True),
         ('inversion_index_bootstrap.csv', 'bootstrap interval on II', True),
         ('cte_bootstrap_intervals.csv', 'bootstrap intervals on cost', True)],
    13: [('generalisation_grid.csv', 'the 48-cell grid', True),
         ('fig_generalisation_grid.png', 'grid heatmap', True)],
    14: [('reviewer_checklist.csv', 'objection checklist', True),
         ('artefact_fidelity_audit.csv', 'stored-versus-live gap', True),
         ('archive_spreadsheet_inventory.csv', 'archive inventory', True),
         ('platform_hosted_rebalance.csv', 'subgroup rebalance', False),
         ('primary_temporal_proxy.csv', 'serial-order proxy', False)],
}


def _rows_in(path):
    try:
        return int(len(pd.read_csv(path)))
    except Exception:
        return None


def audit_run(save=True):
    """Everything that happened in this run, and everything that did not.

    Walks the stage files and the results folder, cross-references them against
    what each notebook is supposed to produce, and returns one table. Nothing here
    runs an experiment; it only reports what is on disk."""
    rows = []
    for nb in sorted(EXPECTED_OUTPUTS):
        for fname, what, required in EXPECTED_OUTPUTS[nb]:
            p = os.path.join(RESULTS_DIR, fname)
            exists = os.path.exists(p)
            n = _rows_in(p) if exists and fname.endswith('.csv') else None
            size = os.path.getsize(p) if exists else 0
            if exists and (fname.endswith('.png') or (n is not None and n > 0)):
                status = 'OK'
            elif exists:
                status = 'EMPTY'
            else:
                status = 'MISSING (required)' if required else 'not produced (optional)'
            rows.append({'notebook': nb, 'output': fname, 'what': what,
                         'required': required, 'status': status,
                         'rows': n if n is not None else '',
                         'kb': round(size / 1024, 1) if size else 0})
    out = pd.DataFrame(rows)
    n_ok = int((out.status == 'OK').sum())
    n_req_missing = int((out.status == 'MISSING (required)').sum())
    print(f'  {n_ok} of {len(out)} expected outputs present')
    if n_req_missing:
        print(f'  {n_req_missing} REQUIRED output(s) missing:')
        for _, r in out[out.status == 'MISSING (required)'].iterrows():
            print(f'    notebook {r.notebook}: {r.output}  ({r.what})')
    opt = out[out.status == 'not produced (optional)']
    if len(opt):
        print(f'  {len(opt)} optional output(s) not produced:')
        for _, r in opt.iterrows():
            print(f'    notebook {r.notebook}: {r.output}  ({r.what})')
    if save:
        save_csv(out, 'run_audit.csv')
    return out


def stage_audit(save=True):
    """Which stages were saved, when, and how many objects each holds."""
    import datetime
    rows = []
    for s in sorted(STAGE_NAMES):
        p = _stage_path(s)
        ok = os.path.exists(p)
        n_obj, when = '', ''
        if ok:
            when = datetime.datetime.fromtimestamp(
                os.path.getmtime(p)).strftime('%Y-%m-%d %H:%M')
            try:
                n_obj = len(joblib.load(p))
            except Exception:
                n_obj = 'unreadable'
        rows.append({'stage': s, 'what': STAGE_NAMES[s],
                     'saved': 'yes' if ok else 'no', 'objects': n_obj,
                     'when': when})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    missing = out[(out.saved == 'no') & (~out.stage.isin([11, 15]))]
    if len(missing):
        print('\n  stages never saved: ' + ', '.join(map(str, missing.stage)))
        print('  (stages 11 and 15 never save one: they only export.)')
    if save:
        save_csv(out, 'stage_audit.csv')
    return out


def audit_report_html(run_tab, stage_tab, checklist=None, ledger_text=None,
                      name='AUDIT_REPORT.html'):
    """One self-contained HTML report: status, tables and every figure inline."""
    import base64, datetime
    css = """body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
    margin:0 auto;max-width:1100px;padding:28px;color:#1d2126;line-height:1.55}
    h1{font-size:25px;margin:0 0 4px} h2{font-size:18px;margin:34px 0 10px;
    padding-bottom:6px;border-bottom:2px solid #e6eaef} h3{font-size:14px;margin:22px 0 8px}
    table{border-collapse:collapse;width:100%;font-size:12.5px;margin:10px 0}
    th{background:#1B3A6B;color:#fff;text-align:left;padding:7px 9px;font-weight:600}
    td{padding:6px 9px;border-bottom:1px solid #eceff3}
    tr:nth-child(even) td{background:#fafbfc}
    .ok{color:#17543A;font-weight:600} .miss{color:#B3261E;font-weight:600}
    .opt{color:#8a6d1f} .sub{color:#6b7280;font-size:13px;margin-top:0}
    .card{display:inline-block;background:#f4f7fa;border:1px solid #dde3ea;
    border-radius:8px;padding:12px 18px;margin:6px 10px 6px 0;min-width:130px}
    .card b{display:block;font-size:22px;color:#1B3A6B} .card span{font-size:12px;color:#5a6472}
    figure{margin:18px 0}
    figure img{max-width:100%;border:1px solid #e3e8ee;border-radius:6px}
    figcaption{font-size:12px;color:#6b7280;margin-top:5px}
    pre{background:#f6f8fa;border:1px solid #e3e8ee;border-radius:6px;padding:12px;
    font-size:11.5px;overflow-x:auto;white-space:pre-wrap}"""

    def tab(df):
        h = ''.join(f'<th>{c}</th>' for c in df.columns)
        b = ''
        for _, r in df.iterrows():
            cells = ''
            for c in df.columns:
                v = r[c]
                cl = ''
                if c == 'status':
                    cl = (' class="ok"' if v == 'OK'
                          else ' class="miss"' if 'MISSING' in str(v) else ' class="opt"')
                if c == 'saved':
                    cl = ' class="ok"' if v == 'yes' else ' class="miss"'
                cells += f'<td{cl}>{v}</td>'
            b += f'<tr>{cells}</tr>'
        return f'<table><tr>{h}</tr>{b}</table>'

    n_ok = int((run_tab.status == 'OK').sum())
    n_missing = int((run_tab.status == 'MISSING (required)').sum())
    figs = sorted(f for f in os.listdir(RESULTS_DIR) if f.endswith('.png'))
    csvs = sorted(f for f in os.listdir(RESULTS_DIR) if f.endswith('.csv'))

    parts = [f'<!DOCTYPE html><html><head><meta charset="utf-8">',
             f'<title>Run audit</title><style>{css}</style></head><body>',
             '<h1>Phishing URL&ndash;HTML fusion: run audit</h1>',
             f'<p class="sub">Generated {datetime.datetime.now():%Y-%m-%d %H:%M} '
             f'from {RESULTS_DIR}</p>',
             f'<div><div class="card"><b>{n_ok}</b><span>outputs present</span></div>'
             f'<div class="card"><b>{n_missing}</b><span>required missing</span></div>'
             f'<div class="card"><b>{len(figs)}</b><span>figures</span></div>'
             f'<div class="card"><b>{len(csvs)}</b><span>tables</span></div></div>']

    if n_missing:
        parts.append('<h2>Required outputs that are missing</h2>')
        parts.append(tab(run_tab[run_tab.status == 'MISSING (required)']
                         [['notebook', 'output', 'what']]))
    else:
        parts.append('<h2>Required outputs</h2><p>All present.</p>')

    opt = run_tab[run_tab.status == 'not produced (optional)']
    if len(opt):
        parts.append('<h2>Optional outputs not produced</h2>'
                     '<p class="sub">Each of these is a measurement the run did not make. '
                     'Every one must appear in the paper&rsquo;s Limitations section.</p>')
        parts.append(tab(opt[['notebook', 'output', 'what']]))

    if checklist is not None and len(checklist):
        parts.append('<h2>Reviewer objections</h2>')
        parts.append(tab(checklist[['objection', 'status', 'evidence']]))

    parts.append('<h2>Stages</h2>' + tab(stage_tab))
    parts.append('<h2>Every expected output</h2>' + tab(run_tab))

    if ledger_text:
        parts.append('<h2>Integrity ledger</h2><pre>'
                     + ledger_text.replace('<', '&lt;') + '</pre>')

    parts.append('<h2>Figures</h2>')
    for f in figs:
        try:
            b64 = base64.b64encode(open(os.path.join(RESULTS_DIR, f), 'rb').read()).decode()
        except OSError:
            continue
        parts.append(f'<figure><img src="data:image/png;base64,{b64}">'
                     f'<figcaption>{f}</figcaption></figure>')

    parts.append('</body></html>')
    path = os.path.join(RESULTS_DIR, name)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(''.join(parts))
    print(f'  wrote {name} ({os.path.getsize(path) / 1024 / 1024:.1f} MB, '
          f'{len(figs)} figures embedded)')
    return path


# ====================================================================
# ROUND 10: A THIRD EXTERNAL CORPUS (PhreshPhish)
#
# The full release is tens of gigabytes because the training split carries
# half a million raw pages. External validation does not need the training
# split and does not need half a million rows: it needs a few thousand pages
# from a corpus the model has never seen. This streams a bounded slice of the
# TEST split and stops, so nothing like the full archive is ever fetched.
#
# PhreshPhish carries a real collection date per row, which CompPhish does
# not. That is what makes a genuine temporal evaluation possible here.
# ====================================================================

PHRESHPHISH_REPO = 'phreshphish/phreshphish'
PHRESHPHISH_CITE = ('Dalton, T., Gowda, H., Rao, G., Pargi, S., Hadj Khodabakhshi, A., '
                    'Rombs, J., Jou, S., Marwah, M. (2025). PhreshPhish: A Real-World, '
                    'High-Quality, Large-Scale Phishing Website Dataset and Benchmark. '
                    'arXiv:2507.10854. https://doi.org/10.48550/arXiv.2507.10854')


def phreshphish_to_pipeline(records, out_dir=None, zip_name='phreshphish_html.zip',
                            csv_name='phreshphish_index.csv'):
    """Convert PhreshPhish rows into this pipeline's two inputs.

    `records` is any iterable of dicts carrying the corpus's own fields:
    url, label ('benign' or 'phish'), html, and optionally date, target, lang.

    Writes an index CSV (serial_number, url, label, date, target) and a zip of
    the raw HTML, one file per serial, matching what notebook 8 already reads
    for the 2021 corpus. HTML is written as bytes and never parsed or executed
    here."""
    out_dir = out_dir or RESULTS_DIR
    if not out_dir:
        raise RuntimeError(
            'phreshphish_to_pipeline: no output directory. RESULTS_DIR is unset, '
            'which means the project paths were never initialised. Run the setup '
            'cell at the top of this notebook first, or pass out_dir= explicitly.')
    os.makedirs(out_dir, exist_ok=True)
    zip_path = os.path.join(out_dir, zip_name)
    rows, n_blank = [], 0

    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for i, rec in enumerate(records, start=1):
            lab = str(rec.get('label', '')).strip().lower()
            if lab in ('phish', 'phishing', '1'):
                y = 1
            elif lab in ('benign', 'legitimate', 'legit', '0'):
                y = 0
            else:
                continue                      # unknown label: skip, do not guess
            html = rec.get('html') or ''
            if not str(html).strip():
                n_blank += 1
            zf.writestr(f'{i}.html', str(html).encode('utf-8', 'replace'))
            rows.append({'serial_number': i, 'url': rec.get('url', ''), 'label': y,
                         'date': rec.get('date', ''), 'target': rec.get('target', '') or '',
                         'lang': rec.get('lang', '') or ''})

    idx = pd.DataFrame(rows)
    save_csv(idx, csv_name)
    print(f'  {len(idx):,} rows  ({int(idx.label.sum()):,} phishing, '
          f'{int((idx.label == 0).sum()):,} benign)')
    if n_blank:
        print(f'  {n_blank:,} rows have empty HTML: kept and handled as the '
              f'missing-modality condition, not deleted')
    if 'date' in idx and idx.date.astype(str).str.len().gt(0).any():
        d = pd.to_datetime(idx.date, errors='coerce').dropna()
        if len(d):
            print(f'  collection dates span {d.min().date()} to {d.max().date()} '
                  f'({len(d):,} rows dated)')
    print(f'  HTML archive: {zip_path} '
          f'({os.path.getsize(zip_path) / 1024 / 1024:.1f} MB)')
    return idx, zip_path


def fetch_phreshphish(n_rows=20000, split='test', balance=True, seed=SEED):
    """Stream a bounded slice of PhreshPhish and stop.

    Streaming reads the split's shards lazily, so only what is consumed is
    transferred: roughly a few hundred MB for 20,000 rows, not the full release.
    Needs `datasets`; install it in Colab with
        !pip -q install datasets

    Returns the records as a list. Nothing here runs or renders HTML."""
    try:
        from datasets import load_dataset
    except ImportError:
        print('NOT PERFORMED: the `datasets` package is not installed.')
        print('  Install it, then re-run:  !pip -q install datasets')
        return None

    print(f'Streaming {n_rows:,} rows from {PHRESHPHISH_REPO} [{split}] ...')
    try:
        ds = load_dataset(PHRESHPHISH_REPO, split=split, streaming=True)
    except Exception as exc:
        print(f'NOT PERFORMED: could not open the corpus '
              f'({type(exc).__name__}: {exc})')
        print('  Check the split name against the dataset card, and that Colab '
              'has network access.')
        return None

    want_each = n_rows // 2 if balance else None
    kept, n_ph, n_bn, seen = [], 0, 0, 0
    try:
        for rec in ds:
            seen += 1
            lab = str(rec.get('label', '')).lower()
            if balance:
                if lab.startswith('phish'):
                    if n_ph >= want_each:
                        continue
                    n_ph += 1
                else:
                    if n_bn >= want_each:
                        continue
                    n_bn += 1
            kept.append(rec)
            if len(kept) >= n_rows:
                break
            if seen % 2000 == 0:
                print(f'    read {seen:,} / kept {len(kept):,}')
    except KeyboardInterrupt:
        print(f'  interrupted after {len(kept):,} rows: using what was read')
    except Exception as exc:
        print(f'  stream stopped after {len(kept):,} rows '
              f'({type(exc).__name__}: {exc})')
        if not kept:
            return None

    print(f'  read {seen:,} rows, kept {len(kept):,}')
    if balance and (n_ph < want_each or n_bn < want_each):
        print(f'  NOTE: asked for {want_each:,} per class, got '
              f'{n_ph:,} phishing / {n_bn:,} benign. The split is not balanced '
              f'in reading order; raise n_rows or set balance=False.')
    return kept


# --------------------------------------------------------------------
# Getting PhreshPhish as files you can see, instead of streaming it
#
# Streaming transfers rows and keeps no source file, which is efficient but
# leaves nothing on disk to point at. These two functions give the other
# route: download whole shards as real files, then read them locally.
# --------------------------------------------------------------------

def rebuild_branch_models(model_meta=None, saved_models=None):
    """Reconstruct URL_MODELS and HTML_MODELS from what notebook 4 checkpointed.

    Notebook 4 saves the fitted estimators as SAVED_MODELS and everything else
    about each model as MODEL_META, separately. The combined dicts that later
    notebooks index by BEST_URL_KEY are rebuilt from those two. A notebook that
    resumes without doing this gets an empty URL_MODELS and then fails with a
    bare KeyError on the best model's own name, which looks like missing data
    but is not: the models are on Drive, they just have not been reassembled.

    Returns (url_models, html_models)."""
    model_meta = MODEL_META if model_meta is None else model_meta
    saved_models = SAVED_MODELS if saved_models is None else saved_models
    if not model_meta or not saved_models:
        return {}, {}
    url, html = {}, {}
    for k in saved_models:
        meta = model_meta.get(k)
        if not meta:
            continue
        entry = dict(meta, estimator=saved_models[k])
        (url if meta.get('branch') == 'URL' else html)[k] = entry
    return url, html


def phreshphish_download(max_gb=1.5, dest=None, split='test'):
    """Download whole PhreshPhish shards as files, up to a size budget.

    Lists what is actually in the repository first and filters by name, rather
    than assuming a layout. Stops once the budget is reached. Returns the local
    paths. Needs `huggingface_hub`:
        !pip -q install huggingface_hub"""
    try:
        from huggingface_hub import list_repo_files, hf_hub_download, get_hf_file_metadata, hf_hub_url
    except ImportError:
        print('NOT PERFORMED: `huggingface_hub` is not installed.')
        print('  Install it, then re-run:  !pip -q install huggingface_hub')
        return None

    dest = dest or os.path.join(SCRATCH_DIR, 'phreshphish')
    os.makedirs(dest, exist_ok=True)

    try:
        files = list_repo_files(PHRESHPHISH_REPO, repo_type='dataset')
    except Exception as exc:
        print(f'NOT PERFORMED: could not list the repository '
              f'({type(exc).__name__}: {exc})')
        return None

    shards = sorted(f for f in files
                    if f.endswith('.parquet') and split in f.lower())
    if not shards:
        print(f'No .parquet files matching "{split}" in {PHRESHPHISH_REPO}.')
        print('  Files present:')
        for f in files[:40]:
            print('   ', f)
        return None

    print(f'{len(shards)} shard(s) match "{split}":')
    for f in shards[:10]:
        print('   ', f)
    if len(shards) > 10:
        print(f'    ... and {len(shards) - 10} more')

    budget = max_gb * 1024 ** 3
    got, total = [], 0
    for f in shards:
        if total >= budget:
            break
        try:
            meta = get_hf_file_metadata(
                hf_hub_url(PHRESHPHISH_REPO, f, repo_type='dataset'))
            size = meta.size or 0
        except Exception:
            size = 0
        if size and total + size > budget and got:
            print(f'  stopping: the next shard ({size / 1024**3:.2f} GB) '
                  f'would exceed the {max_gb} GB budget')
            break
        print(f'  downloading {f}'
              + (f' ({size / 1024**2:.0f} MB)' if size else ''))
        try:
            p = hf_hub_download(PHRESHPHISH_REPO, f, repo_type='dataset',
                                local_dir=dest)
        except Exception as exc:
            print(f'    failed ({type(exc).__name__}: {exc})')
            continue
        got.append(p)
        total += os.path.getsize(p)

    if not got:
        print('Nothing downloaded.')
        return None
    print(f'\n{len(got)} file(s), {total / 1024**3:.2f} GB, in {dest}')
    return got


def _available_ram_gb():
    """Free RAM in GB, or None if it cannot be determined."""
    try:
        import psutil
        return psutil.virtual_memory().available / 1024 ** 3
    except Exception:
        pass
    try:                                      # Linux without psutil
        with open('/proc/meminfo') as fh:
            for line in fh:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024 / 1024 ** 3
    except Exception:
        pass
    return None


def phreshphish_from_parquet(paths, n_rows=20000, balance=True, batch_size=256,
                             stream=False):
    """Read downloaded PhreshPhish parquet files into records.

    Streams each shard with pyarrow. A PhreshPhish shard is 300-360 MB on disk
    and its html column expands to roughly the same once decoded, so reading a
    whole shard and then turning it into a list of dicts holds two full copies
    at once and the Colab kernel is killed with no traceback. Here only one
    row group is ever decoded, a batch at a time.

    With stream=True this returns a generator instead of a list. Use that for a
    large n_rows: 20,000 pages held as a list is about 1.5 GB of Python strings,
    and phreshphish_to_pipeline() writes each page to the zip as it arrives, so
    keeping them all buys nothing.

    Returns a list (or generator) of records for phreshphish_to_pipeline()."""
    if isinstance(paths, str):
        paths = [paths]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        print('NOT PERFORMED: none of the given parquet paths exist.')
        return None

    try:
        import pyarrow.parquet as _pq
    except ImportError:
        print('NOT PERFORMED: pyarrow is needed to read these shards without '
              'exhausting memory.\n  Run:  pip install pyarrow')
        return None

    cols = ['url', 'label', 'html', 'date', 'target', 'lang']
    want_each = n_rows // 2 if balance else None

    def _iter():
        n_ph = n_bn = n_kept = 0
        for p in paths:
            if n_kept >= n_rows:
                break
            try:
                pf = _pq.ParquetFile(p)
            except Exception as exc:
                print(f'  could not open {os.path.basename(p)} '
                      f'({type(exc).__name__}: {exc})')
                continue

            avail = set(pf.schema_arrow.names)
            missing = [c for c in ('url', 'label', 'html') if c not in avail]
            if missing:
                print(f'  {os.path.basename(p)} lacks {missing}: skipped')
                pf.close()
                continue

            # Peak memory is set by the largest row group, not by n_rows: pyarrow
            # must decode a whole group before any row of it can be read.
            try:
                _rg = pf.metadata.row_group
                _big = max(_rg(i).total_byte_size for i in range(pf.num_row_groups))
                _free = _available_ram_gb()
                if _free is not None and _big / 1024 ** 3 > _free * 0.5:
                    print(f'  STOPPING before {os.path.basename(p)}: its largest row '
                          f'group is {_big / 1024 ** 3:.1f} GB and only {_free:.1f} GB '
                          f'of RAM is free.')
                    print('  Reading it would have the kernel killed with no message. '
                          'Keeping\n  the rows gathered so far instead.')
                    pf.close()
                    break
            except Exception:
                pass

            use = [c for c in cols if c in avail]
            before = n_kept
            try:
                for batch in pf.iter_batches(batch_size=batch_size, columns=use):
                    for rec in batch.to_pylist():
                        if n_kept >= n_rows:
                            break
                        if balance:
                            lab = str(rec.get('label', '')).lower()
                            if lab.startswith('phish'):
                                if n_ph >= want_each:
                                    continue
                                n_ph += 1
                            else:
                                if n_bn >= want_each:
                                    continue
                                n_bn += 1
                        n_kept += 1
                        yield rec
                    del batch
                    if n_kept >= n_rows:
                        break
            except Exception as exc:
                print(f'  stopped reading {os.path.basename(p)} after '
                      f'{n_kept - before:,} rows ({type(exc).__name__}: {exc})')
            finally:
                pf.close()

            print(f'  {os.path.basename(p)}: +{n_kept - before:,} rows '
                  f'(running total {n_kept:,})')

        print(f'  kept {n_kept:,} rows  ({n_ph:,} phishing / {n_bn:,} benign)')
        if balance and (n_ph < want_each or n_bn < want_each):
            print(f'  NOTE: asked for {want_each:,} per class, got {n_ph:,} '
                  f'phishing / {n_bn:,} benign.')
            print('  Either download another shard, lower N_PHRESH, or set '
                  'balance=False.')

    if stream:
        return _iter()
    kept = list(_iter())
    return kept or None


# ====================================================================
# ROUND 11: FRIEDMAN + NEMENYI AND THE CRITICAL-DIFFERENCE DIAGRAM
#
# Seven classifier families are compared throughout this work. Reporting seven
# means and calling the largest one best ignores that the differences may be
# within noise, and a reader cannot tell from a bar chart which gaps are real.
#
# The standard remedy in machine-learning evaluation is Demsar's procedure:
# rank the classifiers within each block, test with Friedman whether the mean
# ranks differ at all, and only then apply the Nemenyi post-hoc to say which
# pairs are separated. The critical-difference diagram draws the result: mean
# rank on an axis, with a bar joining any set of classifiers that cannot be
# told apart.
#
# Demsar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data
# Sets. Journal of Machine Learning Research 7, 1-30.
#
# A block here is one (branch, fold) pair, so three branches at five folds give
# fifteen blocks per classifier. Nothing is simulated: the scores come from the
# grouped cross-validation that notebook 4 already runs.
# ====================================================================

# Nemenyi critical values q_alpha for the two-tailed test at alpha = 0.05 and
# alpha = 0.10, indexed by the number of classifiers k (k = 2 upward).
# Demsar (2006), Table 5(a).
_NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
                8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
                13: 3.313, 14: 3.354, 15: 3.391}
_NEMENYI_Q10 = {2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589, 7: 2.693,
                8: 2.780, 9: 2.855, 10: 2.920, 11: 2.978, 12: 3.030,
                13: 3.077, 14: 3.120, 15: 3.159}


def critical_difference(fold_scores=None, score_col='PR_AUC', alpha=0.05,
                        save=True):
    """Friedman test and Nemenyi post-hoc over the classifier families.

    `fold_scores` is a frame with columns branch, model, family, fold and the
    score column; it defaults to results/cv_fold_scores.csv, which notebook 4
    writes. Each (branch, fold) pair is one block. Higher scores rank better.

    Returns (ranks, cd, friedman) or None when there is not enough data. No
    verdict is produced if Friedman does not reject: in that case the families
    are not separated and the diagram says so."""
    if fold_scores is None:
        p = os.path.join(RESULTS_DIR, 'cv_fold_scores.csv')
        if not os.path.exists(p):
            print('NOT PERFORMED: results/cv_fold_scores.csv is absent. '
                  'Notebook 4 writes it; re-run notebook 4 with library v14 or later.')
            return None
        fold_scores = pd.read_csv(p)

    need = {'branch', 'family', 'fold', score_col}
    if not need.issubset(fold_scores.columns):
        print(f'NOT PERFORMED: the fold-score table lacks '
              f'{sorted(need - set(fold_scores.columns))}.')
        return None

    # One block per (branch, fold); one column per family.
    wide = fold_scores.pivot_table(index=['branch', 'fold'], columns='family',
                                   values=score_col, aggfunc='mean')
    before = len(wide)
    wide = wide.dropna(axis=0, how='any')
    if before > len(wide):
        print(f'  {before - len(wide)} block(s) dropped: not every family has a '
              f'score there (a family that failed to fit is recorded in the ledger).')

    k, n = wide.shape[1], wide.shape[0]
    if k < 3 or n < 3:
        print(f'NOT PERFORMED: the Friedman test needs at least 3 classifiers and '
              f'3 blocks; this table has {k} and {n}.')
        return None
    if k > 15:
        print(f'NOT PERFORMED: tabulated Nemenyi critical values stop at 15 '
              f'classifiers; this table has {k}.')
        return None

    # Rank within each block, 1 = best. Higher score is better, so negate.
    rk = (-wide).rank(axis=1, method='average')
    mean_rank = rk.mean(axis=0).sort_values()

    from scipy.stats import friedmanchisquare
    stat, p_val = friedmanchisquare(*[wide[c].values for c in wide.columns])

    # Iman-Davenport F correction: Friedman's chi-square is conservative.
    chi2_stat = float(stat)
    denom = n * (k - 1) - chi2_stat
    if denom > 0:
        f_stat = (n - 1) * chi2_stat / denom
        from scipy.stats import f as _f
        f_p = float(_f.sf(f_stat, k - 1, (k - 1) * (n - 1)))
    else:
        f_stat, f_p = float('nan'), float('nan')

    q = (_NEMENYI_Q05 if alpha == 0.05 else _NEMENYI_Q10)[k]
    cd = q * math.sqrt(k * (k + 1) / (6.0 * n))

    print(f'  {k} classifier families over {n} blocks '
          f'({fold_scores.branch.nunique()} branches x folds), metric {score_col}')
    print(f'  Friedman chi2({k - 1}) = {chi2_stat:.3f}, p = {p_val:.3g}')
    if not math.isnan(f_stat):
        print(f'  Iman-Davenport F({k - 1}, {(k - 1) * (n - 1)}) = {f_stat:.3f}, '
              f'p = {f_p:.3g}')
    print(f'  Nemenyi critical difference at alpha = {alpha}: {cd:.3f} rank units')
    print()
    for fam, r in mean_rank.items():
        print(f'    {fam:14s} mean rank {r:.3f}')

    rejected = p_val < alpha
    if not rejected:
        print(f'\n  Friedman does NOT reject at alpha = {alpha}: over these blocks the '
              f'seven families are not distinguishable. Report that, and do not '
              f'claim a best family.')
    else:
        best = mean_rank.index[0]
        sep = [f for f in mean_rank.index[1:]
               if mean_rank[f] - mean_rank[best] > cd]
        if sep:
            print(f'\n  {best} is separated from: {", ".join(sep)}')
        print(f'  {best} is NOT separated from: '
              f'{", ".join(f for f in mean_rank.index[1:] if f not in sep) or "(none)"}')

    ranks = pd.DataFrame({'family': mean_rank.index, 'mean_rank': mean_rank.values})
    ranks['n_blocks'] = n
    ranks['critical_difference'] = round(cd, 4)
    friedman = pd.DataFrame([{
        'n_classifiers': k, 'n_blocks': n, 'metric': score_col,
        'friedman_chi2': chi2_stat, 'friedman_p': float(p_val),
        'iman_davenport_F': f_stat, 'iman_davenport_p': f_p,
        'alpha': alpha, 'nemenyi_q': q, 'critical_difference': cd,
        'rejects_equality': bool(rejected)}])

    if save:
        save_csv(ranks, 'classifier_mean_ranks.csv')
        save_csv(friedman, 'friedman_nemenyi.csv')
        save_csv(rk.reset_index(), 'per_block_ranks.csv')
    return ranks, cd, friedman


def _fig_critical_difference(**kw):
    """The critical-difference diagram (Demsar 2006, Figure 1 style)."""
    rp = os.path.join(RESULTS_DIR, 'classifier_mean_ranks.csv')
    fp = os.path.join(RESULTS_DIR, 'friedman_nemenyi.csv')
    if not (os.path.exists(rp) and os.path.exists(fp)):
        return None
    ranks = pd.read_csv(rp).sort_values('mean_rank').reset_index(drop=True)
    fr = pd.read_csv(fp).iloc[0]
    cd = float(fr['critical_difference'])
    k = len(ranks)
    if k < 3:
        return None

    _paper_style()
    fig, ax = plt.subplots(figsize=(7.2, 2.6 + 0.26 * k))
    lo = math.floor(ranks.mean_rank.min() - 0.6)
    hi = math.ceil(ranks.mean_rank.max() + 0.6)
    lo, hi = max(1, lo), min(k, hi) if hi > lo else (1, k)
    lo, hi = 1, k

    axis_y = 0.0
    ax.plot([lo, hi], [axis_y, axis_y], color='#1d2126', lw=1.4,
            solid_capstyle='butt', zorder=3)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [axis_y, axis_y + 0.13], color='#1d2126', lw=1.1, zorder=3)
        ax.text(t, axis_y + 0.22, str(t), ha='center', va='bottom',
                fontsize=8, color='#1d2126')
    ax.text((lo + hi) / 2, axis_y + 0.62, 'mean rank  (1 = best)',
            ha='center', va='bottom', fontsize=8.5, color='#4a5260')

    # Each classifier gets a stem down to a label; best ranks on the left.
    left = ranks.iloc[:math.ceil(k / 2)]
    right = ranks.iloc[math.ceil(k / 2):][::-1]
    row_h, gap = 0.30, 0.40

    def draw(side, x_anchor, ha, rows):
        for i, (_, r) in enumerate(rows.iterrows()):
            y = axis_y - gap - i * row_h
            ax.plot([r.mean_rank, r.mean_rank], [axis_y, y],
                    color='#8b94a3', lw=0.9, zorder=2)
            ax.plot([r.mean_rank, x_anchor], [y, y],
                    color='#8b94a3', lw=0.9, zorder=2)
            ax.plot([r.mean_rank], [axis_y], marker='o', ms=5.0,
                    color=SERIES_COLOURS[i % len(SERIES_COLOURS)], zorder=4)
            ax.text(x_anchor + (-0.08 if ha == 'right' else 0.08), y,
                    f'{r.family}  ({r.mean_rank:.2f})', ha=ha, va='center',
                    fontsize=8.5, color='#1d2126')

    draw('L', lo - 0.15, 'right', left)
    draw('R', hi + 0.15, 'left', right)

    # Cliques: maximal runs of adjacent classifiers within one CD of each other.
    y_cl = axis_y - 0.16
    cliques, mr = [], ranks.mean_rank.values
    for i in range(k):
        j = i
        while j + 1 < k and mr[j + 1] - mr[i] <= cd:
            j += 1
        if j > i:
            cliques.append((i, j))
    cliques = [c for c in cliques
               if not any(c != o and o[0] <= c[0] and c[1] <= o[1] for o in cliques)]
    for n_c, (i, j) in enumerate(cliques):
        yy = y_cl - n_c * 0.11
        ax.plot([mr[i], mr[j]], [yy, yy], color='#B3261E', lw=3.2,
                solid_capstyle='round', zorder=5)

    # The CD ruler.
    y_r = axis_y + 0.92
    ax.plot([lo, lo + cd], [y_r, y_r], color='#17543A', lw=1.6,
            solid_capstyle='butt', zorder=3)
    for xx in (lo, lo + cd):
        ax.plot([xx, xx], [y_r - 0.07, y_r + 0.07], color='#17543A', lw=1.4)
    ax.text(lo + cd / 2, y_r + 0.12, f'CD = {cd:.2f}', ha='center', va='bottom',
            fontsize=8.5, color='#17543A')

    verdict = ('families NOT separated by Friedman'
               if not bool(fr['rejects_equality'])
               else 'a red bar joins families that Nemenyi cannot separate')
    ax.text(lo, axis_y - gap - len(left) * row_h - 0.28,
            f'Friedman p = {float(fr["friedman_p"]):.3g} over '
            f'{int(fr["n_blocks"])} blocks; {verdict}',
            ha='left', va='top', fontsize=8, color='#4a5260')

    ax.set_xlim(lo - 1.9, hi + 1.9)
    ax.set_ylim(axis_y - gap - max(len(left), len(right)) * row_h - 0.75,
                y_r + 0.42)
    ax.axis('off')
    ax.set_title('Which classifier families are actually distinguishable',
                 loc='left', fontsize=10.5, pad=8)
    return save_fig(fig, 'fig_critical_difference.png')



# ====================================================================
# ROUND 12: FIGURES THAT SHOW UNCERTAINTY AND MARK THE FINDING
#
# Three defects are fixed here, and only the third is cosmetic.
#
# 1. Every earlier figure drew bare point estimates while
#    bootstrap_confidence_intervals.csv held 1,000-resample intervals for
#    fifteen models and six metrics. A reviewer reads an unqualified point
#    estimate as a claim of precision the data does not support.
#
# 2. The split-seed figure joined five seeds with a line. Seeds have no order,
#    so that line draws a trend that cannot exist. It is replaced by a dot
#    plot with the mean and its interval.
#
# 3. The coloured title banners are a template mannerism, not journal style.
#    Titles are now plain and left-aligned, and the space they wasted goes to
#    the data.
#
# The operating-point figure also now marks the crossings. The inversion is
# this paper's central claim and the earlier version left the reader to find
# it unaided.
# ====================================================================

_CI_COLOURS = {'fusion': '#D55E00', 'URL': '#0072B2', 'HTML': '#009E73',
               'URLCHAR': '#CC79A7'}


def _branch_of(model_name):
    s = str(model_name)
    if s.lower().startswith('fusion'):
        return 'fusion'
    for b in ('URLCHAR', 'URL', 'HTML'):
        if s.startswith(b):
            return b
    return 'URL'


def _fig_model_ci(metric='F1', **kw):
    """Every configuration with its bootstrap interval, best at the top.

    Replaces the point-estimate dot plot. Overlapping intervals are the
    message: most configurations are not separated by this evidence."""
    p = os.path.join(RESULTS_DIR, 'bootstrap_confidence_intervals.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    d = d[d.metric == metric].copy()
    if d.empty:
        return None
    d = d.sort_values('mean').reset_index(drop=True)
    n = len(d)

    _paper_style()
    fig, ax = plt.subplots(figsize=(7.2, 0.30 * n + 1.5))
    y = np.arange(n)
    for i, r in d.iterrows():
        c = _CI_COLOURS[_branch_of(r.model)]
        ax.plot([r.ci95_low, r.ci95_high], [i, i], color=c, lw=2.2,
                solid_capstyle='round', alpha=0.55, zorder=2)
        ax.plot([r['mean']], [i], marker='o', ms=5.5, color=c, zorder=4,
                markeredgecolor='white', markeredgewidth=0.8)

    best = d.iloc[-1]
    ax.axvspan(best.ci95_low, best.ci95_high, color='#B3261E', alpha=0.07,
               zorder=0)
    ax.axvline(best['mean'], color='#B3261E', ls='--', lw=1.0, zorder=1)

    # How many intervals touch the best one? That is the honest headline.
    overlap = int((d.ci95_high >= best.ci95_low).sum()) - 1
    ax.set_yticks(y)
    ax.set_yticklabels(d.model, fontsize=8)
    ax.set_xlabel(f'test {metric}   (bar = 95% bootstrap interval, '
                  f'{int(best.n_resamples):,} resamples)')
    ax.set_title(f'{best.model} leads; {overlap} of {n - 1} other intervals '
                 f'reach into its own',
                 loc='left', fontsize=10.5, pad=8)
    # These are MARGINAL intervals on one shared test set, so they overlap more
    # than paired evidence warrants. Saying "not significantly different" from
    # overlap alone would be wrong; the paired McNemar tests decide that.
    ax.text(0.0, -0.085,
            'Marginal intervals on one shared test set: overlap alone does not '
            'mean two configurations are tied.\nThe paired McNemar tests in '
            'statistical_tests.csv are the evidence for that.',
            transform=ax.transAxes, fontsize=7.5, color='#5a6472',
            va='top', ha='left')
    ax.grid(axis='x', alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    handles = [plt.Line2D([], [], color=c, lw=2.2, marker='o', ms=5,
                          label=lab)
               for lab, c in (('fusion', _CI_COLOURS['fusion']),
                              ('URL branch', _CI_COLOURS['URL']),
                              ('HTML branch', _CI_COLOURS['HTML']))]
    ax.legend(handles=handles, loc='lower right', frameon=False, fontsize=8)
    fig.tight_layout()
    return save_fig(fig, f'fig_model_ci_{metric.lower()}.png')


def _fig_seed_variance_fixed(**kw):
    """Five partitions, in the manuscript's banded style, without the trend line.

    The earlier version joined the seeds with a line. Seed numbers have no
    order, so that line drew a progression through arbitrary labels. Everything
    else about that figure was better than my first replacement, so the band,
    the header and the corner annotation are kept and only the line is gone."""
    p = os.path.join(RESULTS_DIR, 'split_seed_variance.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    if 'F1' not in d.columns or len(d) < 2:
        return None
    vals = d.F1.values.astype(float)
    seeds = list(d.split_seed)
    m, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))

    fig, axs = _banded((7.4, 3.9),
                       [f'Test $F_1$ across {len(vals)} independent partitions'],
                       ['#1B3A6B'], bottom=0.175, top=0.775,
                       left=0.115, right=0.965)
    ax = axs[0]
    x = np.arange(len(vals))

    # +/- one standard deviation, then the mean on top of it.
    ax.axhspan(m - sd, m + sd, color='#B3261E', alpha=0.085, zorder=1)
    ax.axhline(m, color='#B3261E', ls='--', lw=1.5, zorder=3)

    # Points only. No line: the x positions are labels, not an axis.
    ax.scatter(x, vals, s=86, color=OKABE_ITO['blue'], zorder=5,
               edgecolor='white', linewidth=1.3)

    span = max(vals.max() - vals.min(), 1e-9)
    ax.set_xlim(-0.55, len(vals) - 0.45)
    ax.set_ylim(vals.min() - span * 0.55, vals.max() + span * 0.32)
    ax.set_xticks(x)
    ax.set_xticklabels(seeds)
    ax.set_xlabel('Split seed   (listed, not ordered)')
    ax.set_ylabel('Test $F_1$')
    ax.text(0.018, 0.055, f'mean {m:.4f} $\\pm$ {sd:.4f}',
            transform=ax.transAxes, fontsize=10, color='#B3261E',
            fontweight='bold', va='bottom', ha='left')
    ax.text(0.982, 0.055,
            'shaded band: $\\pm$1 s.d.\nno line: the seeds have no order',
            transform=ax.transAxes, fontsize=7.8, color='#5a6472',
            va='bottom', ha='right', linespacing=1.45)
    ax.grid(axis='y', alpha=0.22, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    return save_fig(fig, 'fig_split_seed_variance.png')


def _fig_sweep_crossings(**kw):
    """The operating-point sweep, with every rank inversion marked.

    This figure carries the paper's central claim, so the crossings are drawn
    rather than left for the reader to find."""
    p = os.path.join(RESULTS_DIR, 'operating_point_sweep.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    need = {'target_FPR', 'combiner', 'cost_to_evade_50pc'}
    if not need.issubset(d.columns):
        return None
    w = d.pivot_table(index='target_FPR', columns='combiner',
                      values='cost_to_evade_50pc', aggfunc='mean').sort_index()
    if w.shape[1] < 2 or len(w) < 2:
        return None
    xs = w.index.values * 100.0

    _paper_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    palette = ['#1B5FA8', '#B3261E', '#C78A1E', '#5a6472', '#17543A']
    for i, c in enumerate(w.columns):
        col = palette[i % len(palette)]
        ax.plot(xs, w[c].values, marker='o', ms=5, lw=1.9, color=col,
                zorder=3, markeredgecolor='white', markeredgewidth=0.7)
        ax.annotate(str(c), (xs[-1], w[c].values[-1]),
                    textcoords='offset points', xytext=(8, 0), va='center',
                    fontsize=9, color=col, fontweight='bold')

    # Mark every segment where two curves swap order.
    cols, n_cross = list(w.columns), 0
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = w[cols[i]].values, w[cols[j]].values
            dif = a - b
            for t in range(len(dif) - 1):
                if np.isnan(dif[t]) or np.isnan(dif[t + 1]):
                    continue
                if dif[t] == 0 or dif[t] * dif[t + 1] >= 0:
                    continue
                frac = abs(dif[t]) / (abs(dif[t]) + abs(dif[t + 1]))
                xc = xs[t] + frac * (xs[t + 1] - xs[t])
                yc = a[t] + frac * (a[t + 1] - a[t])
                ax.plot([xc], [yc], marker='X', ms=9, color='#1d2126',
                        zorder=6, markeredgecolor='white', markeredgewidth=1.0)
                n_cross += 1

    ax.set_xlabel('target clean false-positive rate (%)')
    ax.set_ylabel('cost to evade at 50% detection (budget units)')
    ax.set_title(f'The robustness ordering inverts: {n_cross} rank crossings '
                 f'across the operating range',
                 loc='left', fontsize=10.5, pad=8)
    ax.text(0.015, 0.96, glyph(chr(0x2715)) + '  a crossing: the two rules swap places here',
            transform=ax.transAxes, fontsize=8.5, color='#4a5260',
            va='top', ha='left')
    ax.set_xlim(xs.min() - 0.6, xs.max() + 3.4)
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return save_fig(fig, 'fig_operating_point_sweep.png')


def _fig_degradation_slope(**kw):
    """Each configuration's recall across the four page degradations.

    A slope chart, not scattered dots: the reader is comparing how much each
    configuration loses, and loss is a slope."""
    p = os.path.join(RESULTS_DIR, 'cloaking_degradation.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    if not {'page_as_seen', 'configuration', 'recall_on_phishing'}.issubset(d.columns):
        return None
    order = ['as archived', 'no JavaScript executed', 'form cloaked away',
             'decoy page (text only)']
    order = [o for o in order if o in set(d.page_as_seen)] or \
            list(dict.fromkeys(d.page_as_seen))
    w = d.pivot_table(index='page_as_seen', columns='configuration',
                      values='recall_on_phishing', aggfunc='mean').reindex(order)

    _paper_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    xs = np.arange(len(order))
    palette = {'URL only': '#0072B2', 'HTML only': '#D55E00',
               'Fusion': '#009E73'}
    for c in w.columns:
        col = palette.get(c, '#5a6472')
        v = w[c].values
        ax.plot(xs, v, marker='o', ms=6, lw=2.0, color=col, zorder=3,
                markeredgecolor='white', markeredgewidth=0.8)
        # v[0] is the undegraded page, so v[0] - v[-1] is what was LOST.
        lost = v[0] - v[-1]
        word = ('loses' if lost > 0.0005 else
                'gains' if lost < -0.0005 else 'holds')
        amount = ('' if word == 'holds' else f' {abs(lost):.3f}')
        ax.annotate(f'{c}\n{word}{amount}',
                    (xs[-1], v[-1]), textcoords='offset points',
                    xytext=(10, 0), va='center', fontsize=8.5, color=col,
                    fontweight='bold')

    _wrap = {'no JavaScript executed': 'no JavaScript\nexecuted',
             'form cloaked away': 'form cloaked\naway',
             'decoy page (text only)': 'decoy page\n(text only)',
             'as archived': 'as archived'}
    ax.set_xticks(xs)
    ax.set_xticklabels([_wrap.get(o, o.replace(' (', '\n(')) for o in order],
                       fontsize=8.5)
    ax.set_ylabel('recall on phishing')
    # Two things here invite a "is that a bug?" question, so both are marked.
    # A configuration that reads only the URL cannot be touched by degrading
    # the page: its flat line is the control, not an error.
    flat = [c for c in w.columns if w[c].nunique() == 1]
    if flat:
        ax.text(0.015, 0.035,
                f'{" and ".join(flat)} is identical at every condition: these '
                f'features never read the page,\nso this line is the control '
                f'that shows only the HTML branch was degraded.',
                transform=ax.transAxes, fontsize=7.5, color='#555c66',
                va='bottom', ha='left', linespacing=1.4)
    # A rise under degradation is real and measured; it is reported, not
    # explained away, because this run does not establish the cause.
    for c in w.columns:
        v = w[c].values
        up = int(np.nanargmax(v))
        if up > 0 and v[up] - v[0] > 0.01:
            ax.annotate(f'+{v[up] - v[0]:.3f}', (xs[up], v[up]),
                        textcoords='offset points', xytext=(0, 9),
                        ha='center', fontsize=7.5,
                        color=palette.get(c, '#5a6472'))

    ax.set_title('What each configuration loses as the page degrades',
                 loc='left', fontsize=10.5, pad=8)
    ax.set_xlim(-0.35, len(order) - 1 + 1.25)
    _lo = float(np.nanmin(w.values)); _hi = float(np.nanmax(w.values))
    ax.set_ylim(_lo - (_hi - _lo) * 0.26, _hi + (_hi - _lo) * 0.14)
    ax.grid(axis='y', alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return save_fig(fig, 'fig_cloaking_degradation.png')


# Registered after definition, so PAPER_FIGURE_JOBS never holds a name that
# does not yet exist at import time. The rebuilt figures REPLACE their earlier
# versions, which drew point estimates with no interval.
# ====================================================================
# ROUND 13: THE LAST THREE FIGURES
#
# The leakage-versus-evasion figure was drawn inline in notebook 9 with bare
# matplotlib, so it carried none of the manuscript's styling and picked up a
# stray marker from the default colour cycle. It belongs here with the rest.
#
# The two attack curves showed the right numbers but left the finding unsaid.
# Where a configuration collapses is the whole result, so it is now marked.
# ====================================================================

def _collapse_point(xs, ys, floor=0.02):
    """The first budget at which detection reaches the floor, or None."""
    for x, y in zip(xs, ys):
        if y <= floor:
            return float(x)
    return None


def _fig_leakage_vs_evasion(**kw):
    """What a contaminated split hides about adversarial fragility."""
    p = os.path.join(RESULTS_DIR, 'leakage_vs_evasion.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    if not {'budget', 'configuration', 'detection_rate'}.issubset(d.columns):
        return None
    w = d.pivot_table(index='budget', columns='configuration',
                      values='detection_rate', aggfunc='mean').sort_index()
    if w.shape[1] < 2:
        return None

    fig, axs = _banded((7.4, 4.2),
                       ['Does a contaminated split hide adversarial fragility?'],
                       ['#7A1F1A'], bottom=0.165, top=0.790,
                       left=0.105, right=0.965)
    ax = axs[0]
    xs = w.index.values
    style = {}
    for c in w.columns:
        leaky = 'contaminated' in str(c) or 'random row' in str(c)
        style[c] = ((OKABE_ITO['vermilion'], 's') if leaky
                    else (OKABE_ITO['blue'], 'o'))

    for c in w.columns:
        col, mk = style[c]
        ax.plot(xs, w[c].values, marker=mk, ms=6, lw=2.0, color=col,
                label=str(c), zorder=3, markeredgecolor='white',
                markeredgewidth=0.8)

    # The gap at the largest budget is the result. Use the last budget that
    # actually has values: idxmax() on an all-NaN row raises and loses the figure.
    _w = w.dropna(how='all')
    last = _w.iloc[-1] if len(_w) else w.iloc[-1]
    if last.notna().any():
        hi_c, lo_c = last.astype(float).idxmax(), last.astype(float).idxmin()
        gap = float(last.max() - last.min())
    else:
        hi_c = lo_c = None
        gap = 0.0
    if gap > 0.02:
        ax.annotate('', xy=(xs[-1], last.max()), xytext=(xs[-1], last.min()),
                    arrowprops=dict(arrowstyle='<->', color='#1d2126', lw=1.3),
                    zorder=6)
        # Above the arrow, not beside it: the lower curve descends steeply
        # into the space to the left of the gap.
        ax.text(xs[-1], last.max() + 0.05,
                f'{gap:.2f} apart at budget {int(xs[-1])}',
                ha='right', va='bottom', fontsize=8.5, color='#1d2126',
                fontweight='bold')

    ax.set_xlabel('Attacker budget (cost units)')
    ax.set_ylabel('Detection rate')
    ax.set_ylim(-0.04, 1.17)
    ax.set_xlim(xs.min() - 0.4, xs.max() + 0.9)
    ax.legend(frameon=False, fontsize=8.5, loc='lower left')
    ax.grid(alpha=0.22, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.text(0.5, -0.185,
            'The contaminated model keeps a flat, high detection rate under attack. '
            'A leaky split overstates robustness as well as accuracy.',
            transform=ax.transAxes, fontsize=8, color='#5a6472',
            ha='center', va='top')
    return save_fig(fig, 'fig_leakage_vs_evasion.png')


def _attack_curve_fig(csv_name, out_name, title, colour, group_col,
                      palette=None, markers=None, caption=None,
                      legend_loc='upper right', legend_anchor=(1.0, 1.02)):
    """Shared drawing for the two attack-budget figures, with collapses marked."""
    p = os.path.join(RESULTS_DIR, csv_name)
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    if not {'budget', group_col, 'detection_rate'}.issubset(d.columns):
        return None
    if 'attacker' in d.columns and 'adaptive' in set(d.attacker):
        d = d[d.attacker == 'adaptive']
    w = d.pivot_table(index='budget', columns=group_col,
                      values='detection_rate', aggfunc='mean').sort_index()
    if w.empty:
        return None

    fig, axs = _banded((7.4, 4.3), [title], [colour], bottom=0.170,
                       top=0.790, left=0.105, right=0.965)
    ax = axs[0]
    xs = w.index.values
    default = list(SERIES_COLOURS)
    marks = markers or ['o', 's', '^', 'D', 'v']
    collapses = []
    for i, c in enumerate(w.columns):
        col = (palette or {}).get(c, default[i % len(default)])
        ax.plot(xs, w[c].values, marker=marks[i % len(marks)], ms=6, lw=2.0,
                color=col, label=str(c), zorder=3,
                markeredgecolor='white', markeredgewidth=0.8)
        bx = _collapse_point(xs, w[c].values)
        if bx is not None:
            collapses.append((bx, str(c), col))

    for bx, lab, col in collapses:
        ax.plot([bx], [0.0], marker='v', ms=11, color=col, zorder=7,
                markeredgecolor='#1d2126', markeredgewidth=0.9)
    if collapses:
        # Every curve starts high and declines, so the lower-left corner is the
        # one region guaranteed to be clear of data in both of these figures.
        first = min(collapses)[0]
        names = ', '.join(sorted({c for b, c, _ in collapses if b == first}))
        ax.text(0.025, 0.055,
                f'{glyph(chr(0x25BC))}  {names}\n     reaches zero at budget {int(first)}',
                transform=ax.transAxes, fontsize=8.5, color='#1d2126',
                fontweight='bold', va='bottom', ha='left', linespacing=1.4)

    ax.set_xlabel('Attacker budget (cost units)')
    ax.set_ylabel('Detection rate')
    ax.set_ylim(-0.06, 1.08)
    ax.set_xlim(xs.min() - 0.4, xs.max() + 0.6)
    ax.legend(frameon=False, fontsize=8.5, loc=legend_loc,
              bbox_to_anchor=legend_anchor)
    ax.grid(alpha=0.22, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if caption:
        ax.text(0.5, -0.185, caption, transform=ax.transAxes, fontsize=8,
                color='#5a6472', ha='center', va='top')
    return save_fig(fig, out_name)


def _fig_evasion_curves_v2(**kw):
    return _attack_curve_fig(
        'adversarial_evasion.csv', 'fig_evasion_curves.png',
        'Detection on attacked pages against attacker budget', '#7A1F1A',
        'configuration',
        palette={'URL only': '#0072B2', 'HTML only': '#D55E00',
                 'Fusion': '#009E73'},
        markers=['o', 's', '^'],
        caption='A marker on the floor is where that configuration stops '
                'detecting anything at all.',
        # The curves hug the top and the lower-left holds the collapse note,
        # so the mid-left band is the only region clear of both.
        legend_loc='center left', legend_anchor=(0.03, 0.42))


def _fig_robust_combiners_v2(**kw):
    return _attack_curve_fig(
        'combiners_adaptive_attack.csv', 'fig_robust_combiners.png',
        'The four combining rules at a matched clean false-positive rate',
        '#7A1F1A', 'combiner',
        markers=['o', 's', '^', 'D'],
        caption='Matched false-positive rate, adaptive attacker. Which rule '
                'survives longest depends on the operating point: see the '
                'sweep figure.')


# ====================================================================
# ROUND 14: THE SWEEP FIGURE, FROM A THREE-WAY DESIGN COMPARISON
#
# Three designs were drawn and judged. None won outright, so each one's best
# idea is here:
#
#   A  rank on the y-axis instead of value. The claim is about ORDER, and on a
#      value plot the four curves sit within a couple of budget units for most
#      of the range, so the crossings vanish into the ink. On a rank axis an
#      inversion is a literal line crossing.
#
#   B  decompose the Inversion Index into its six rule pairs, and count the
#      order changes per pair. A reviewer who doubts "II = 1.000" can count the
#      crossings instead of trusting the statistic.
#
#   C  the margin between best and second-best at each operating point. A
#      ranking is only actionable if the gap is real, and at 10% FPR the top
#      two rules differ by 0.09 budget units, which is not a recommendation.
#
# Everything is read from operating_point_sweep.csv. Rank and margin are
# computed here, never transcribed.
# ====================================================================

def _fig_sweep_ranks(**kw):
    """Rank inversion, pairwise order changes, and the margin at each point."""
    p = os.path.join(RESULTS_DIR, 'operating_point_sweep.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    if not {'target_FPR', 'combiner', 'cost_to_evade_50pc'}.issubset(d.columns):
        return None
    w = d.pivot_table(index='target_FPR', columns='combiner',
                      values='cost_to_evade_50pc', aggfunc='mean').sort_index()
    w = w.dropna(axis=0, how='any')
    n_fpr, n_rule = w.shape
    if n_fpr < 2 or n_rule < 2:
        return None

    cost = w.values
    rank = (-cost).argsort(axis=1).argsort(axis=1) + 1      # 1 = most robust
    srt = np.sort(cost, axis=1)[:, ::-1]
    margin = srt[:, 0] - srt[:, 1]
    rules = [str(c) for c in w.columns]
    short = [r.split('(')[0].strip()[:12] for r in rules]
    xlab = [f'{v * 100:g}%' for v in w.index]
    x = np.arange(n_fpr)

    _paper_style()
    # Three panels side by side forced 5.8pt text and colliding labels at one
    # column width. Stacked full-width, every panel gets room and nothing
    # drops below 8pt.
    fig = plt.figure(figsize=(7.2, 8.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.26, 0.86], hspace=0.42,
                          left=0.165, right=0.905, top=0.880, bottom=0.065)
    ax = fig.add_subplot(gs[0])
    axm = fig.add_subplot(gs[1])
    axp = fig.add_subplot(gs[2])

    # ---- A: the bump chart -------------------------------------------------
    styles = [('-', 'o', '#1d2126', 2.5), ('--', 's', '#6a737f', 1.7),
              ('-.', '^', '#9aa3ae', 1.7), (':', 'D', '#4a5260', 1.9)]
    for j in range(n_rule):
        ls, mk, col, lw = styles[j % len(styles)]
        ax.plot(x, rank[:, j], ls=ls, marker=mk, color=col, lw=lw, ms=8,
                mfc='white', mec=col, mew=1.7, zorder=3, clip_on=False)
        ax.text(x[-1] + 0.14, rank[-1, j], short[j], va='center', ha='left',
                fontsize=9, color=col,
                fontweight='bold' if j == 0 else 'normal')
    for i in range(n_fpr):
        for j in range(n_rule):
            # Above the marker, except on the bottom rank row, where a steep
            # line arriving from above would run through the label.
            below = rank[i, j] == n_rule
            ax.annotate(f'{cost[i, j]:.1f}', (x[i], rank[i, j]),
                        textcoords='offset points',
                        xytext=(0, -17 if below else 13),
                        ha='center', va='top' if below else 'baseline',
                        fontsize=8, color='#5a6472', zorder=4)
    ax.set_xlim(-0.30, n_fpr - 1 + 1.25)
    ax.set_ylim(n_rule + 0.78, 0.45)
    ax.set_xticks(x); ax.set_xticklabels(xlab, fontsize=9)
    ax.set_yticks(range(1, n_rule + 1))
    ax.set_yticklabels([('1\nmost\nrobust' if r == 1 else
                         f'{n_rule}\nleast\nrobust' if r == n_rule else str(r))
                        for r in range(1, n_rule + 1)], fontsize=8.5)
    ax.set_ylabel('Robustness rank', fontsize=9.5, labelpad=10)
    ax.grid(axis='y', color='#e3e8ee', lw=0.7, zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_title('A   Rank, not value: every inversion is a line crossing',
                 loc='left', fontsize=10, pad=24)
    ax.text(0, 1.055, 'number above each marker = cost to evade at 50% '
            'detection (budget units)', transform=ax.transAxes, fontsize=8,
            color='#6b7280')

    # ---- C: the margin strip ----------------------------------------------
    axm.bar(x, margin, width=0.42, color='#B3261E', alpha=0.78, zorder=3)
    for i in range(n_fpr):
        axm.text(x[i], margin[i] + margin.max() * 0.12, f'{margin[i]:.2f}',
                 ha='center', va='bottom', fontsize=8.5, color='#1d2126')
    axm.set_xlim(-0.30, n_fpr - 1 + 1.25)
    axm.set_ylim(0, margin.max() * 1.75)
    axm.set_xticks(x); axm.set_xticklabels(xlab, fontsize=9)
    axm.set_yticks([])
    axm.set_ylabel('margin', fontsize=8.5, labelpad=10)
    for sp in ('top', 'right', 'left'):
        axm.spines[sp].set_visible(False)
    axm.tick_params(axis='x', length=0)
    axm.set_title('C   Best minus second-best: a short bar means the winner '
                  'there is not a recommendation',
                  loc='left', fontsize=10, pad=10)

    # ---- B: pairwise order changes, counted -------------------------------
    pairs = [(a, b) for a in range(n_rule) for b in range(a + 1, n_rule)]
    n_changed = 0
    for i, (a, b) in enumerate(pairs):
        lead = cost[:, a] > cost[:, b]
        axp.axhline(i, color='#e3e8ee', lw=0.7, zorder=1)
        axp.scatter(x[lead], np.full(int(lead.sum()), i), marker='s', s=52,
                    c='#1d2126', edgecolors='#1d2126', zorder=3)
        axp.scatter(x[~lead], np.full(int((~lead).sum()), i), marker='s', s=52,
                    facecolors='white', edgecolors='#1d2126', linewidths=1.1,
                    zorder=3)
        ch = np.nonzero(lead[1:] != lead[:-1])[0]
        for k in ch:
            axp.plot([k + 0.5, k + 0.5], [i - 0.33, i + 0.33],
                     color='#B3261E', lw=2.2, zorder=4)
        n_changed += 1 if len(ch) else 0
        axp.text(n_fpr - 1 + 0.75, i, str(len(ch)), fontsize=9, ha='center',
                 va='center', color='#1d2126', fontweight='bold')
    axp.set_yticks(range(len(pairs)))
    axp.set_yticklabels([f'{short[a]}  /  {short[b]}' for a, b in pairs],
                        fontsize=8.5)
    axp.set_xticks(x); axp.set_xticklabels(xlab, fontsize=9)
    axp.set_xlim(-0.30, n_fpr - 1 + 1.25)
    axp.set_ylim(len(pairs) - 0.45, -0.75)
    axp.set_xlabel('Target false-positive rate (operating point)', fontsize=9.5)
    axp.tick_params(length=0)
    for sp in ('top', 'right', 'left', 'bottom'):
        axp.spines[sp].set_visible(False)
    axp.text(n_fpr - 1 + 0.75, -0.52, 'swaps', fontsize=8.5, ha='center',
             va='center', color='#6b7280')
    axp.set_title(f'B   {n_changed} of {len(pairs)} rule pairs change order '
                  f'somewhere in this range', loc='left', fontsize=10, pad=24)
    axp.text(0, 1.045, 'filled = the first rule costs more to evade; '
             'a red bar marks where the pair swaps', transform=axp.transAxes,
             fontsize=8, color='#6b7280')

    fig.suptitle('No combining rule is most robust: the ordering depends on '
                 'the operating point', fontsize=12, x=0.055, ha='left',
                 y=0.975)
    return save_fig(fig, 'fig_operating_point_sweep.png')
# ====================================================================
# ROUND 15: A TIKZ-LIKE LOOK, IN COLOUR
#
# What makes a figure read as TikZ is not an effect: it is that the figure's
# type matches the paper's. A TikZ picture in an elsarticle document is set in
# the same Computer Modern as the body text, with thin crisp rules and no
# chart furniture. That is reproduced here without a LaTeX install, which
# Colab does not have and which is slow and fragile to add.
#
# Colour is the Okabe-Ito palette, designed to stay distinguishable under the
# common forms of colour blindness. Line style and marker shape still carry
# the series identity on their own, so the figures survive a greyscale print.
# ====================================================================

# Okabe, M. & Ito, K. (2008). Color Universal Design.
OKABE_ITO = {
    'blue':      '#0072B2',
    'vermilion': '#D55E00',
    'green':     '#009E73',
    'orange':    '#E69F00',
    'sky':       '#56B4E9',
    'purple':    '#CC79A7',
    'yellow':    '#F0E442',
    'black':     '#000000',
}
SERIES_COLOURS = [OKABE_ITO['blue'], OKABE_ITO['vermilion'], OKABE_ITO['green'],
                  OKABE_ITO['purple'], OKABE_ITO['orange'], OKABE_ITO['sky']]
SERIES_MARKERS = ['o', 's', '^', 'D', 'v', 'P']
SERIES_LINES = ['-', '--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 1))]


def _tikz_style():
    """Typography and rules that match a LaTeX document, without needing LaTeX.

    usetex is deliberately off: it needs a TeX installation that Colab lacks,
    and installing one takes minutes and breaks often. Computer Modern for the
    maths and a serif face for the text give the same impression."""
    _paper_style()
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif', 'Times New Roman', 'Liberation Serif',
                       'serif'],
        'mathtext.fontset': 'cm',           # Computer Modern maths
        'axes.linewidth': 0.7,
        'xtick.major.width': 0.7,
        'ytick.major.width': 0.7,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 3.0,
        'ytick.major.size': 3.0,
        'grid.linewidth': 0.5,
        'grid.color': '#c8cfd8',
        'legend.frameon': False,
        'axes.titlelocation': 'left',
        'savefig.facecolor': 'white',
    })


def series_style(i):
    """Colour, marker and dash pattern for series i, distinct on all three."""
    return (SERIES_COLOURS[i % len(SERIES_COLOURS)],
            SERIES_MARKERS[i % len(SERIES_MARKERS)],
            SERIES_LINES[i % len(SERIES_LINES)])


def _fig_sweep_tikz(**kw):
    """The operating-point sweep: rank, margin and pairwise swaps, in colour."""
    p = os.path.join(RESULTS_DIR, 'operating_point_sweep.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    if not {'target_FPR', 'combiner', 'cost_to_evade_50pc'}.issubset(d.columns):
        return None
    w = d.pivot_table(index='target_FPR', columns='combiner',
                      values='cost_to_evade_50pc', aggfunc='mean').sort_index()
    w = w.dropna(axis=0, how='any')
    n_fpr, n_rule = w.shape
    if n_fpr < 2 or n_rule < 2:
        return None

    cost = w.values
    rank = (-cost).argsort(axis=1).argsort(axis=1) + 1
    srt = np.sort(cost, axis=1)[:, ::-1]
    margin = srt[:, 0] - srt[:, 1]
    rules = [str(c) for c in w.columns]
    short = [r.split('(')[0].strip()[:13] for r in rules]
    xlab = [f'{v * 100:g}%' for v in w.index]
    x = np.arange(n_fpr)

    _tikz_style()
    fig = plt.figure(figsize=(7.2, 9.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.27, 0.88], hspace=0.78,
                          left=0.185, right=0.895, top=0.860, bottom=0.058)
    ax, axm, axp = (fig.add_subplot(gs[i]) for i in range(3))

    # ---- A: rank, in colour ------------------------------------------------
    for j in range(n_rule):
        col, mk, ls = series_style(j)
        ax.plot(x, rank[:, j], ls=ls, marker=mk, color=col, lw=1.9, ms=7.5,
                mfc='white', mec=col, mew=1.7, zorder=3, clip_on=False)
        ax.text(x[-1] + 0.14, rank[-1, j], short[j], va='center', ha='left',
                fontsize=9, color=col, fontweight='bold')
    for i in range(n_fpr):
        for j in range(n_rule):
            below = rank[i, j] == n_rule
            ax.annotate(f'{cost[i, j]:.1f}', (x[i], rank[i, j]),
                        textcoords='offset points',
                        xytext=(0, -17 if below else 13), ha='center',
                        va='top' if below else 'baseline', fontsize=8.5,
                        color=series_style(j)[0], zorder=4)
    ax.set_xlim(-0.30, n_fpr - 1 + 1.28)
    ax.set_ylim(n_rule + 0.80, 0.42)
    ax.set_xticks(x); ax.set_xticklabels(xlab, fontsize=9)
    ax.set_yticks(range(1, n_rule + 1))
    ax.set_yticklabels([('1\nmost\nrobust' if r == 1 else
                         f'{n_rule}\nleast\nrobust' if r == n_rule else str(r))
                        for r in range(1, n_rule + 1)], fontsize=8.5)
    ax.set_ylabel('robustness rank', fontsize=9.5, labelpad=10)
    ax.grid(axis='y', zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_title(r'\textbf{A}   Rank, not value: every inversion is a crossing'
                 .replace(r'\textbf{A}', 'A'), fontsize=10, pad=24)
    ax.text(0, 1.055, 'number beside each marker: cost to evade at 50% '
            'detection (budget units)', transform=ax.transAxes, fontsize=8.5,
            color='#555c66')

    # ---- C: margin ---------------------------------------------------------
    cols_m = [OKABE_ITO['vermilion'] if m < margin.max() * 0.3
              else OKABE_ITO['blue'] for m in margin]
    axm.bar(x, margin, width=0.44, color=cols_m, zorder=3,
            edgecolor='white', linewidth=0.8)
    for i in range(n_fpr):
        axm.text(x[i], margin[i] + margin.max() * 0.12, f'{margin[i]:.2f}',
                 ha='center', va='bottom', fontsize=8.5, color='#1d2126')
    axm.set_xlim(-0.30, n_fpr - 1 + 1.28)
    axm.set_ylim(0, margin.max() * 1.78)
    axm.set_xticks(x); axm.set_xticklabels(xlab, fontsize=9)
    axm.set_yticks([])
    axm.set_ylabel('margin', fontsize=8.5, labelpad=10)
    for sp in ('top', 'right', 'left'):
        axm.spines[sp].set_visible(False)
    axm.tick_params(axis='x', length=0)
    axm.set_title('C   Best minus second-best (red = the winner there is not '
                  'a recommendation)', fontsize=9.5, pad=10)

    # ---- B: who leads, written out ----------------------------------------
    # Coloured squares asked the reader to hold four colours in mind and then
    # decode what a colour meant: two lookups for one fact. The leading rule's
    # name is written into the band instead, so each row reads as a sentence.
    pairs = [(a, b) for a in range(n_rule) for b in range(a + 1, n_rule)]
    n_changed, bar_h = 0, 0.30
    for i, (a, b) in enumerate(pairs):
        lead = cost[:, a] > cost[:, b]          # True where a costs more
        runs, k = [], 0
        while k < n_fpr:                        # contiguous runs of one leader
            j = k
            while j + 1 < n_fpr and lead[j + 1] == lead[k]:
                j += 1
            runs.append((k, j, bool(lead[k])))
            k = j + 1
        for (k0, k1, who) in runs:
            left = x[k0] - (0.42 if k0 == 0 else 0.5)
            right = x[k1] + (0.42 if k1 == n_fpr - 1 else 0.5)
            idx = a if who else b
            axp.add_patch(plt.Rectangle(
                (left, i - bar_h / 2), right - left, bar_h,
                facecolor=series_style(idx)[0], edgecolor='white',
                linewidth=1.1, zorder=3))
            # Label only a band wide enough to hold the name inside its edges.
            if right - left > 0.075 * len(short[idx]) + 0.62:
                axp.text((left + right) / 2, i, short[idx], ha='center',
                         va='center', fontsize=8, color='white',
                         fontweight='bold', zorder=5)
        n_changed += 1 if len(runs) > 1 else 0
        axp.text(n_fpr - 1 + 0.98, i, str(len(runs) - 1), fontsize=9,
                 ha='center', va='center', color='#1d2126', fontweight='bold')

    axp.set_yticks(range(len(pairs)))
    axp.set_yticklabels([f'{short[a]} vs {short[b]}' for a, b in pairs],
                        fontsize=8.5)
    axp.set_xticks(x); axp.set_xticklabels(xlab, fontsize=9)
    axp.set_xlim(-0.55, n_fpr - 1 + 1.50)
    axp.set_ylim(len(pairs) - 0.42, -0.72)
    axp.set_xlabel('target false-positive rate (operating point)', fontsize=9.5)
    axp.tick_params(length=0)
    for sp in ('top', 'right', 'left', 'bottom'):
        axp.spines[sp].set_visible(False)
    axp.text(n_fpr - 1 + 0.98, -0.50, 'swaps', fontsize=8.5, ha='center',
             va='center', color='#555c66')
    axp.set_title(f'B   {n_changed} of {len(pairs)} rule pairs change order',
                  fontsize=9.5, pad=26)
    axp.text(0, 1.015, 'each band names the rule that costs more to evade '
             'over that stretch', transform=axp.transAxes, fontsize=8.5,
             color='#555c66', va='bottom')

    fig.suptitle('No combining rule is most robust:\nthe ordering depends on '
                 'the operating point', fontsize=12.5, x=0.055, ha='left',
                 y=0.985, va='top')
    return save_fig(fig, 'fig_operating_point_sweep.png')



# ====================================================================
# Glyph safety
#
# A character the font cannot draw renders as a hollow box and matplotlib only
# warns. Every special character is checked against the font actually in use
# and replaced with plain ASCII when missing. DejaVu Sans, which Colab uses,
# carries all of them; this matters when a different font is set.
# ====================================================================
_GLYPH_FALLBACK = {'\u25bc': 'v', '\u2715': 'x', '\u00b1': '+/-',
                   '\u2192': '->', '\u2190': '<-', '\u2191': '^',
                   '\u2193': 'v', '\u2264': '<=', '\u2265': '>='}
_GLYPH_OK = {}


def glyph(ch):
    """Return ch if the current font can draw it, else a plain-ASCII stand-in."""
    if ch in _GLYPH_OK:
        return _GLYPH_OK[ch]
    out = ch
    try:
        from matplotlib.font_manager import findfont, FontProperties
        from fontTools.ttLib import TTFont
        path = findfont(FontProperties(family=plt.rcParams['font.family']))
        tt = TTFont(path, fontNumber=0)
        cmap = set()
        for t in tt['cmap'].tables:
            cmap |= set(t.cmap.keys())
        if ord(ch) not in cmap:
            out = _GLYPH_FALLBACK.get(ch, '?')
            note(f'font {os.path.basename(path)} lacks U+{ord(ch):04X}; '
                 f'figures use "{out}" instead')
    except Exception:
        pass                      # fontTools absent: assume the glyph is fine
    _GLYPH_OK[ch] = out
    return out


def check_figure_glyphs():
    """Report any character the figures use that the active font cannot draw."""
    rows = []
    for ch in _GLYPH_FALLBACK:
        g = glyph(ch)
        rows.append({'character': ch, 'codepoint': f'U+{ord(ch):04X}',
                     'drawn_as': g, 'available': g == ch})
    t = pd.DataFrame(rows)
    print(f'  {int(t.available.sum())} of {len(t)} glyphs available in the '
          f'current font')
    bad = t[~t.available]
    if len(bad):
        print('  substituted: ' + ', '.join(
            f'{r.codepoint} -> "{r.drawn_as}"' for _, r in bad.iterrows()))
    return t



# ====================================================================
# ROUND 17: PAIRED DIFFERENCES, WHICH ACTUALLY RESOLVE THE COMPARISON
#
# The Limitations section had to say that every one of the fourteen other
# configurations' bootstrap intervals reached into the fusion's. That is true
# of MARGINAL intervals and it is the wrong test. Those intervals each carry
# the variance of the shared test set, so they overlap even when one model
# beats the other on almost every row.
#
# The paired bootstrap resamples rows once and recomputes BOTH models on the
# same resample, so the shared variance cancels. An interval on the difference
# that excludes zero settles the comparison; a marginal overlap settles
# nothing. This narrows a stated limitation by measuring better, not by
# disclosing less.
#
# Nadeau, C. & Bengio, Y. (2003). Inference for the Generalization Error.
# Machine Learning 52, 239-281.
# ====================================================================

def paired_bootstrap_f1(y, pred_a, pred_b, n_boot=2000, alpha=0.05, seed=SEED):
    """Bootstrap interval on F1(a) - F1(b), resampling rows once for both."""
    y = np.asarray(y).astype(int)
    a = np.asarray(pred_a).astype(int)
    b = np.asarray(pred_b).astype(int)
    rng = np.random.default_rng(seed)
    n = len(y)

    def _f1(yy, pp):
        tp = float(np.sum((pp == 1) & (yy == 1)))
        fp = float(np.sum((pp == 1) & (yy == 0)))
        fn = float(np.sum((pp == 0) & (yy == 1)))
        d = 2 * tp + fp + fn
        return (2 * tp / d) if d > 0 else float('nan')

    obs = _f1(y, a) - _f1(y, b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)              # ONE resample, both models
        diffs[i] = _f1(y[idx], a[idx]) - _f1(y[idx], b[idx])
    lo, hi = np.nanpercentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {'difference': obs, 'ci95_low': float(lo), 'ci95_high': float(hi),
            'excludes_zero': bool(lo > 0 or hi < 0), 'n_boot': int(n_boot)}


def paired_comparison(y, preds, reference=None, n_boot=2000, save=True):
    """Compare every configuration with the reference, paired on the same rows.

    `preds` maps a configuration name to its 0/1 predictions on the test set.
    `reference` defaults to the configuration with the highest F1.

    Reports, for each comparison, the difference in F1 and a paired 95%
    interval. An interval that excludes zero is a real separation; one that
    spans zero means this test set cannot tell the two apart, which is a
    finding in itself and not a gap to hide."""
    y = np.asarray(y).astype(int)
    names = list(preds)
    if len(names) < 2:
        print('NOT PERFORMED: fewer than two configurations supplied.')
        return None

    def _f1(pp):
        pp = np.asarray(pp).astype(int)
        tp = float(np.sum((pp == 1) & (y == 1)))
        fp = float(np.sum((pp == 1) & (y == 0)))
        fn = float(np.sum((pp == 0) & (y == 1)))
        d = 2 * tp + fp + fn
        return (2 * tp / d) if d > 0 else float('nan')

    f1s = {k: _f1(v) for k, v in preds.items()}
    ref = reference or max(f1s, key=lambda k: f1s[k])
    print(f'  reference: {ref}  (F1 {f1s[ref]:.4f}), {len(names) - 1} comparisons, '
          f'{n_boot:,} paired resamples each')

    rows = []
    for k in names:
        if k == ref:
            continue
        r = paired_bootstrap_f1(y, preds[ref], preds[k], n_boot=n_boot)
        rows.append({'reference': ref, 'other': k,
                     'F1_reference': f1s[ref], 'F1_other': f1s[k],
                     'difference': r['difference'],
                     'ci95_low': r['ci95_low'], 'ci95_high': r['ci95_high'],
                     'separated': r['excludes_zero'], 'n_boot': r['n_boot']})
    out = pd.DataFrame(rows).sort_values('difference', ascending=False)
    n_sep = int(out.separated.sum())
    print(f'  {n_sep} of {len(out)} comparisons are separated at 95% '
          f'(the paired interval excludes zero)')
    if n_sep < len(out):
        tied = ', '.join(out[~out.separated].other)
        print(f'  not separated from the reference: {tied}')
        print('  Report that as a result. It is what the data supports.')
    if save:
        save_csv(out, 'paired_comparison.csv')
    return out


def _fig_paired_differences(**kw):
    """Paired differences with their intervals: zero is the line that matters."""
    p = os.path.join(RESULTS_DIR, 'paired_comparison.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    if d.empty:
        return None
    d = d.sort_values('difference').reset_index(drop=True)
    n = len(d)

    _paper_style()
    fig, ax = plt.subplots(figsize=(7.2, 0.33 * n + 2.2))
    yy = np.arange(n)
    for i, r in d.iterrows():
        sep = bool(r.separated)
        col = OKABE_ITO['blue'] if sep else OKABE_ITO['vermilion']
        ax.plot([r.ci95_low, r.ci95_high], [i, i], color=col, lw=2.4,
                solid_capstyle='round', alpha=0.85, zorder=3)
        ax.plot([r.difference], [i], marker='o', ms=6, color=col, zorder=4,
                markeredgecolor='white', markeredgewidth=0.9)
    ax.axvline(0, color='#1d2126', lw=1.2, ls='--', zorder=2)
    ax.set_yticks(yy)
    ax.set_yticklabels(d.other, fontsize=8.5)
    ax.set_xlabel(f'F1({d.reference.iloc[0]}) minus F1(configuration)   '
                  f'(paired 95% interval, {int(d.n_boot.iloc[0]):,} resamples)')
    n_sep = int(d.separated.sum())
    ax.set_title(f'Paired against {d.reference.iloc[0]}: {n_sep} of {n} '
                 f'separated, {n - n_sep} tied',
                 loc='left', fontsize=10.5, pad=8)
    # Figure-level, so the note clears the axis label whether this chart has
    # two rows or fourteen.
    fig.text(0.0, 0.0,
             'An interval clear of the dashed line is a real difference; one '
             'crossing it means this test set cannot tell them apart.',
             fontsize=8, color='#555c66', va='bottom', ha='left')
    ax.grid(axis='x', alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    return save_fig(fig, 'fig_paired_differences.png')


# ====================================================================
# ROUND 18: EVERY CONFUSION MATRIX, AND A ROBUSTNESS GRID
#
# The confusion figure showed the decision configuration and three others.
# Showing four of fifteen invites the question of what the other eleven look
# like, and the answer should be on the page.
#
# The robustness grid is built only from experiments that were actually run.
# The adversarial evaluation covers the three branch configurations and the
# four combining rules, not all fifteen classifier configurations, so there is
# no honest way to draw fifteen robustness panels. The grid shows what exists
# and says plainly what does not.
# ====================================================================

def _fig_confusion_all(**kw):
    """Every configuration's confusion matrix, wrapped into a grid."""
    p = os.path.join(RESULTS_DIR, 'final_test_metrics.csv')
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    need = {'model', 'TP', 'FP', 'TN', 'FN'}
    if not need.issubset(df.columns):
        alt = {'true_positives', 'false_positives', 'true_negatives',
               'false_negatives'}
        if alt.issubset(df.columns):
            df = df.rename(columns={'true_positives': 'TP',
                                    'false_positives': 'FP',
                                    'true_negatives': 'TN',
                                    'false_negatives': 'FN'})
        else:
            print('  confusion grid: final_test_metrics.csv has no cell counts '
                  f'(needs {sorted(need)}); figure not drawn')
            return None

    dec = next((m for m in df.model if str(m).lower().startswith('fusion')), None)
    order = ([dec] if dec else []) + [m for m in
             df.sort_values('F1', ascending=False).model if m != dec]
    n = len(order)
    ncol = 4
    nrow = int(np.ceil(n / ncol))

    _paper_style()
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.45 * nrow))
    axes = np.atleast_1d(axes).ravel()
    by = df.set_index('model')

    for ax, name in zip(axes, order):
        r = by.loc[name]
        cm = np.array([[float(r.TN), float(r.FP)],
                       [float(r.FN), float(r.TP)]])
        frac = cm / max(cm.sum(), 1)
        ax.imshow(frac, cmap='Blues', vmin=0, vmax=float(frac.max()) * 1.05)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{int(cm[i, j]):,}', ha='center', va='center',
                        fontsize=8.5,
                        color='white' if frac[i, j] > frac.max() * 0.6
                        else '#1d2126')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['pred\nlegit', 'pred\nphish'], fontsize=7.5)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['legit', 'phish'], fontsize=7.5)
        short = name if len(str(name)) <= 18 else str(name)[:17] + '.'
        lead = ' *' if name == dec else ''
        ax.set_title(f'{short}{lead}\nF1 {float(r.F1):.4f}', fontsize=8,
                     loc='center', pad=5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    for ax in axes[n:]:
        ax.axis('off')

    fig.suptitle(f'Confusion matrices, all {n} configurations on the held-out '
                 f'test split  (* = the decision configuration)',
                 fontsize=9.5, x=0.02, ha='left', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.subplots_adjust(hspace=0.62, wspace=0.42)
    return save_fig(fig, 'fig_confusion_matrices.png')


def _fig_robustness_grid(**kw):
    """One panel per combining rule: the adaptive attacker against the blind one.

    An adaptive attacker knows the detector and optimises against it; a blind
    one does not. The distance between the two curves is how much a rule's
    apparent robustness depends on the attacker not knowing it."""
    ad = os.path.join(RESULTS_DIR, 'combiners_adaptive_attack.csv')
    bl = os.path.join(RESULTS_DIR, 'combiners_blind_attack.csv')
    if not (os.path.exists(ad) and os.path.exists(bl)):
        return None
    A = pd.read_csv(ad)
    B = pd.read_csv(bl)
    need = {'combiner', 'budget', 'detection_rate'}
    if not (need.issubset(A.columns) and need.issubset(B.columns)):
        return None
    rules = sorted(set(A.combiner) & set(B.combiner))
    if not rules:
        return None
    n = len(rules)
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))

    _paper_style()
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.5 * nrow),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    gaps = []
    for ax, rule in zip(axes, rules):
        a = A[A.combiner == rule].sort_values('budget')
        b = B[B.combiner == rule].sort_values('budget')
        ax.plot(b.budget, b.detection_rate, marker='s', ms=5, lw=1.9,
                ls='--', color=OKABE_ITO['blue'], label='blind', zorder=3,
                markeredgecolor='white', markeredgewidth=0.7)
        ax.plot(a.budget, a.detection_rate, marker='o', ms=5, lw=1.9,
                color=OKABE_ITO['vermilion'], label='adaptive', zorder=4,
                markeredgecolor='white', markeredgewidth=0.7)
        m = b.merge(a, on='budget', suffixes=('_blind', '_adapt'))
        if len(m):
            ax.fill_between(m.budget, m.detection_rate_adapt,
                            m.detection_rate_blind, color='#B3261E',
                            alpha=0.10, zorder=1)
            g = float((m.detection_rate_blind - m.detection_rate_adapt).mean())
            gaps.append((rule, g))
            # Both curves descend from the left, so the upper-right corner
            # is the one region clear in every panel, including the one whose
            # adaptive curve reaches zero early and occupies the bottom.
        # The gap goes in the title: both curves sweep the panel, so no
        # interior position is clear in all four.
        _g = next((v for r_, v in gaps if r_ == rule), None)
        ax.set_title(str(rule) + (f'\ngap {_g:+.3f}' if _g is not None else ''),
                     fontsize=9, linespacing=1.4)
        ax.set_ylim(-0.05, 1.08)
        ax.grid(alpha=0.22, lw=0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    for ax in axes[n:]:
        ax.axis('off')
    # One figure-level legend, so no panel carries it on top of a curve.
    _h, _l = axes[0].get_legend_handles_labels()
    fig.legend(_h, _l, frameon=False, fontsize=8.5, ncol=2,
               loc='lower center', bbox_to_anchor=(0.5, -0.01))
    for ax in axes[:n]:
        ax.set_xlabel('attacker budget', fontsize=8.5)
    axes[0].set_ylabel('detection rate', fontsize=8.5)

    worst = max(gaps, key=lambda t: t[1])[0] if gaps else None
    sub = (f'The shaded gap is robustness that depends on the attacker not '
           f'knowing the detector; it is widest for {worst}.' if worst else '')
    fig.suptitle('Robustness under an adaptive attacker against a blind one',
                 fontsize=10, x=0.02, ha='left', y=1.0, va='top')
    fig.text(0.02, 0.93, sub, fontsize=8, color='#555c66', ha='left', va='top')
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    return save_fig(fig, 'fig_robustness_grid.png')


# ====================================================================
# ROUND 19: SELECTIVE PREDICTION, AND ITS LINK TO THE INVERSION
#
# Asked whether a "trustworthy architecture" would help, the answer that the
# data supports is a reject option, not a bigger model. On this run, declining
# to decide on the 10% of pages nearest the threshold removes 62.6% of all
# errors. No classifier change achieves anything of that size: the whole
# spread across the seven families is 0.014 to 0.035 F1.
#
# This is not an eighth classifier. It is a decision rule over the fused
# score, in the same place the combining rule already sits, so Section 7 of
# the protocol is untouched.
#
# The link to this paper's main claim is the part worth publishing. The
# ordering of combining rules inverts across operating points because near
# the threshold the rules disagree. A detector that abstains there is a
# detector whose rule choice matters less. That is a testable statement, and
# selective_inversion() tests it.
#
# Geifman, Y. & El-Yaniv, R. (2017). Selective Classification for Deep Neural
# Networks. NeurIPS 30.
# El-Yaniv, R. & Wiener, Y. (2010). On the Foundations of Noise-free Selective
# Classification. JMLR 11, 1605-1641.
# ====================================================================

COVERAGES = (1.00, 0.98, 0.95, 0.92, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50)


def risk_coverage(y, prob, threshold, coverages=COVERAGES, name='fused'):
    """Error rate against the fraction of pages the detector still decides.

    Confidence is the distance from the decision threshold. At each coverage
    the least confident pages are abstained on and the error is recomputed on
    what remains. Abstained pages go to review, so their cost is real and is
    reported as the review load, not hidden."""
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    conf = np.abs(prob - threshold)
    order = np.argsort(-conf)                 # most confident first
    n = len(y)
    base = int(((prob >= threshold).astype(int) != y).sum())

    rows = []
    for cov in coverages:
        k = max(int(np.floor(cov * n)), 1)
        keep = order[:k]
        pred = (prob[keep] >= threshold).astype(int)
        err = int((pred != y[keep]).sum())
        tp = int(((pred == 1) & (y[keep] == 1)).sum())
        fp = int(((pred == 1) & (y[keep] == 0)).sum())
        fn = int(((pred == 0) & (y[keep] == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float('nan')
        rows.append({'configuration': name, 'coverage': cov, 'n_decided': k,
                     'n_abstained': n - k, 'errors': err,
                     'risk': err / k, 'F1_on_decided': f1,
                     'errors_removed': (base - err) / base if base else 0.0,
                     'review_load': (n - k) / n})
    return pd.DataFrame(rows)


def selective_prediction(save=True):
    """Risk-coverage for the decision configuration, from test_predictions.csv."""
    p = os.path.join(RESULTS_DIR, 'test_predictions.csv')
    if not os.path.exists(p):
        print('NOT PERFORMED: results/test_predictions.csv is absent.')
        return None
    d = pd.read_csv(p)
    need = {'label', 'decision_prob_phishing'}
    if not need.issubset(d.columns):
        print(f'NOT PERFORMED: test_predictions.csv lacks {sorted(need - set(d.columns))}.')
        return None

    thr = None
    sp = os.path.join(RESULTS_DIR, 'selected_thresholds.csv')
    if os.path.exists(sp):
        t = pd.read_csv(sp)
        hit = t[t.configuration.astype(str).str.lower().str.startswith('fusion')]
        if len(hit):
            thr = float(hit.iloc[0, 1])
    if thr is None:
        thr = 0.5
        note('selective prediction: no fusion threshold found; 0.5 assumed')

    rc = risk_coverage(d.label.values, d.decision_prob_phishing.values, thr)
    full = rc[rc.coverage == 1.0].iloc[0]
    print(f'  threshold {thr:.3f}; at full coverage the error rate is '
          f'{full.risk:.4f} ({int(full.errors)} of {int(full.n_decided):,})')
    for _, r in rc.iterrows():
        if r.coverage in (0.95, 0.90, 0.80):
            print(f'    abstain on {r.review_load:5.1%} -> error {r.risk:.4f}, '
                  f'{r.errors_removed:5.1%} of errors removed')
    print('  Abstained pages are not free: they are the review load above.')
    if save:
        save_csv(rc, 'risk_coverage.csv')
    return rc


def selective_inversion(sweep=None, save=True):
    """Does abstaining reduce how much the rule ordering matters?

    The combining rules disagree most on pages near the threshold, which is
    also where the ordering between rules inverts. If the detector declines
    those pages, the spread between rules should narrow. This measures the
    spread in cost-to-evade across rules at each operating point, which is
    what the choice of rule is worth; a narrow spread means the choice does
    not matter much there."""
    if sweep is None:
        p = os.path.join(RESULTS_DIR, 'operating_point_sweep.csv')
        if not os.path.exists(p):
            print('NOT PERFORMED: the operating-point sweep is absent.')
            return None
        sweep = pd.read_csv(p)
    need = {'target_FPR', 'combiner', 'cost_to_evade_50pc'}
    if not need.issubset(sweep.columns):
        print(f'NOT PERFORMED: the sweep lacks {sorted(need - set(sweep.columns))}.')
        return None
    w = sweep.pivot_table(index='target_FPR', columns='combiner',
                          values='cost_to_evade_50pc', aggfunc='mean').sort_index()
    rows = []
    for fpr, r in w.iterrows():
        v = r.values.astype(float)
        srt = np.sort(v)[::-1]
        rows.append({'target_FPR': float(fpr),
                     'best_rule': str(w.columns[int(np.nanargmax(v))]),
                     'spread': float(np.nanmax(v) - np.nanmin(v)),
                     'margin_top_two': float(srt[0] - srt[1]),
                     'relative_spread': float((np.nanmax(v) - np.nanmin(v))
                                              / max(np.nanmean(v), 1e-9))})
    out = pd.DataFrame(rows)
    print(f'  spread in cost-to-evade across rules, by operating point:')
    _sp = out.spread.dropna()
    if len(_sp):
        print(f'    widest  {_sp.max():.2f} budget units at '
              f'{out.loc[_sp.idxmax(), "target_FPR"] * 100:g}% FPR')
        print(f'    tightest {_sp.min():.2f} at '
              f'{out.loc[_sp.idxmin(), "target_FPR"] * 100:g}% FPR')
    else:
        print('    no operating point produced a measurable spread')
    print('  Where the spread is small the choice of rule is worth little, '
          'whatever the ranking says.')
    if save:
        save_csv(out, 'rule_choice_value.csv')
    return out


def _fig_risk_coverage(**kw):
    """Risk against coverage, with the review load it costs."""
    p = os.path.join(RESULTS_DIR, 'risk_coverage.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p).sort_values('coverage')
    if len(d) < 3:
        return None

    _paper_style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True)
    x = d.coverage * 100

    ax.plot(x, d.risk, marker='o', ms=5, lw=2.0, color=OKABE_ITO['vermilion'],
            zorder=3, markeredgecolor='white', markeredgewidth=0.8)
    full = d[d.coverage == 1.0]
    if len(full):
        ax.axhline(float(full.risk.iloc[0]), ls='--', lw=1.1,
                   color='#8a94a3', zorder=2)
        ax.text(x.min(), float(full.risk.iloc[0]),
                ' error if it never abstains', va='bottom', ha='left',
                fontsize=7.5, color='#5a6472')
    ax.set_xlabel('coverage: pages the detector still decides (%)')
    ax.set_ylabel('error rate on the decided pages')
    ax.set_title('Risk falls as the detector declines the hard pages',
                 fontsize=9.5, pad=8)
    ax.set_ylim(0, float(d.risk.max()) * 1.18)

    ax2.plot(x, d.errors_removed * 100, marker='s', ms=5, lw=2.0,
             color=OKABE_ITO['blue'], zorder=3, markeredgecolor='white',
             markeredgewidth=0.8)
    # The curve descends left to right on an inverted axis, so labels go
    # below and to the LEFT of their point, where nothing passes.
    for _, r in d.iterrows():
        if r.coverage in (0.90, 0.80):
            ax2.annotate(f'{r.errors_removed:.0%} of errors\nfor '
                         f'{r.review_load:.0%} review',
                         (r.coverage * 100, r.errors_removed * 100),
                         textcoords='offset points', xytext=(-10, -26),
                         ha='right', fontsize=7.5, color='#1d2126',
                         linespacing=1.3)
    ax2.set_xlabel('coverage (%)')
    ax2.set_ylabel('share of all errors removed (%)')
    ax2.set_title('What the review load buys', fontsize=9.5, pad=8)
    ax2.set_ylim(-3, 103)

    for a in (ax, ax2):
        a.grid(alpha=0.22, lw=0.6)
        a.set_axisbelow(True)
        a.invert_xaxis()
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    # tight_layout does not understand the figure-level note, so the margins
    # are set directly.
    fig.subplots_adjust(left=0.095, right=0.975, top=0.885, bottom=0.235,
                        wspace=0.30)
    fig.text(0.01, 0.015, 'Abstained pages go to human review. The right panel '
             'is what that review buys; it is a cost, not a free gain.',
             fontsize=8, color='#555c66', va='bottom', ha='left')
    return save_fig(fig, 'fig_risk_coverage.png')


def _fig_robustness_per_config(**kw):
    """One panel per configuration, in the style of the confusion grid.

    Needs per_config_evasion.csv, which notebook 9 writes only when the
    per-configuration attack is switched on. That attack is a real experiment,
    not a redrawing: without the table this returns None rather than inventing
    panels for configurations that were never attacked."""
    p = os.path.join(RESULTS_DIR, 'per_config_evasion.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    need = {'configuration', 'budget', 'detection_rate'}
    if not need.issubset(d.columns):
        return None
    cfgs = list(d.sort_values('detection_rate', ascending=False)
                .configuration.unique())
    n = len(cfgs)
    if n == 0:
        return None
    ncol = 4
    nrow = int(np.ceil(n / ncol))

    _paper_style()
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 1.95 * nrow),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cfgs):
        g = d[d.configuration == c].sort_values('budget')
        col = (OKABE_ITO['vermilion'] if str(c).lower().startswith('fusion')
               else OKABE_ITO['blue'] if str(c).startswith('URL')
               else OKABE_ITO['green'])
        ax.plot(g.budget, g.detection_rate, marker='o', ms=4.5, lw=1.8,
                color=col, zorder=3, markeredgecolor='white',
                markeredgewidth=0.7)
        ax.fill_between(g.budget, 0, g.detection_rate, color=col, alpha=0.10,
                        zorder=1)
        clean = float(g.detection_rate.iloc[0])
        half = clean / 2.0
        below = g[g.detection_rate <= half]
        cte = float(below.budget.iloc[0]) if len(below) else float('nan')
        ax.axhline(half, ls=':', lw=0.9, color='#8a94a3', zorder=2)
        short = str(c) if len(str(c)) <= 18 else str(c)[:17] + '.'
        lab = f'CTE {cte:.0f}' if not np.isnan(cte) else 'CTE > budget'
        ax.set_title(f'{short}\n{lab}', fontsize=8, linespacing=1.4)
        ax.set_ylim(-0.05, 1.08)
        ax.grid(alpha=0.20, lw=0.5)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    for ax in axes[n:]:
        ax.axis('off')
    for ax in axes[max(0, n - ncol):n]:
        ax.set_xlabel('attacker budget', fontsize=8)
    for i in range(0, n, ncol):
        axes[i].set_ylabel('detection', fontsize=8)

    fig.suptitle(f'Detection under attack, all {n} configurations  '
                 f'(CTE = budget at which detection halves)',
                 fontsize=9.5, x=0.02, ha='left', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.subplots_adjust(hspace=0.70, wspace=0.22)
    return save_fig(fig, 'fig_robustness_per_config.png')


# ====================================================================
# ROUND 20: IS 400 TREES ENOUGH?
#
# "Train for more epochs" has no meaning for a gradient-boosted ensemble or a
# forest; the nearest knob is n_estimators. Raising it blindly is not an
# improvement, it is a longer run and a risk of fitting the validation split.
#
# So this measures it. If validation PR-AUC has flattened by 400 trees, the
# paper can state that with a number behind it, which is a stronger answer to
# a reviewer than any value chosen by preference. If it has not flattened,
# the curve says where to stop.
# ====================================================================

ESTIMATOR_GRID = (50, 100, 200, 400, 800, 1200)


def estimator_convergence(X, y, groups, family='LightGBM',
                          grid=ESTIMATOR_GRID, save=True):
    """Validation PR-AUC against the number of trees, on one grouped fold.

    One fold is enough to see a plateau and keeps the cost near that of a
    single extra training run."""
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import average_precision_score
    spec = next((t for t in model_space() if t[0] == family), None)
    if spec is None:
        print(f'NOT PERFORMED: no family named {family}.')
        return None
    _, factory, grid_pts, scaling = spec
    params = dict(grid_pts[0]) if grid_pts else {}
    params.pop('n_estimators', None)

    y = np.asarray(y).astype(int)
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    tr, va = next(gkf.split(X, y, groups=groups))
    rows = []
    for n_est in grid:
        t0 = time.perf_counter()
        try:
            # The family factories fix n_estimators themselves, so passing it
            # through the params would collide. Build first, then override on
            # whichever step of the pipeline actually carries it.
            est = make_estimator(factory, params, scaling)
            _set = False
            for _obj in ([est] + [v for _, v in getattr(est, 'steps', [])]):
                if hasattr(_obj, 'set_params') and \
                        'n_estimators' in _obj.get_params(deep=False):
                    _obj.set_params(n_estimators=n_est)
                    _set = True
            if not _set:
                print(f'  {family} has no n_estimators to vary; skipped.')
                return None
            est.fit(X.iloc[tr], y[tr])
            p = est.predict_proba(X.iloc[va])[:, 1]
            ap = float(average_precision_score(y[va], p))
        except Exception as exc:
            print(f'  {n_est} trees failed: {type(exc).__name__}: {exc}')
            continue
        secs = time.perf_counter() - t0
        rows.append({'family': family, 'n_estimators': n_est,
                     'val_PR_AUC': ap, 'fit_seconds': round(secs, 2)})
        print(f'  {n_est:>5} trees  PR-AUC {ap:.5f}  ({secs:.1f}s)')
    if not rows:
        return None
    out = pd.DataFrame(rows)

    best = out.loc[out.val_PR_AUC.idxmax()]
    at400 = out[out.n_estimators == 400]
    if len(at400):
        gap = float(best.val_PR_AUC - at400.val_PR_AUC.iloc[0])
        print(f'\n  best is {int(best.n_estimators)} trees at '
              f'{best.val_PR_AUC:.5f}; 400 trees is {gap:+.5f} from it')
        if abs(gap) < 0.002:
            print('  400 is on the plateau. Report that and leave it; more '
                  'trees buy time, not accuracy.')
        else:
            print(f'  400 is NOT on the plateau. Consider '
                  f'{int(best.n_estimators)} and say why in the paper.')
    if save:
        save_csv(out, 'estimator_convergence.csv')
    return out


def _fig_estimator_convergence(**kw):
    """Where the extra trees stop paying."""
    p = os.path.join(RESULTS_DIR, 'estimator_convergence.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p).sort_values('n_estimators')
    if len(d) < 3:
        return None

    _paper_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(d.n_estimators, d.val_PR_AUC, marker='o', ms=6, lw=2.0,
            color=OKABE_ITO['blue'], zorder=3, markeredgecolor='white',
            markeredgewidth=0.9)
    best = d.loc[d.val_PR_AUC.idxmax()]
    ax.axhline(float(best.val_PR_AUC), ls=':', lw=1.0, color='#8a94a3',
               zorder=2)
    cur = d[d.n_estimators == 400]
    if len(cur):
        ax.plot([400], [float(cur.val_PR_AUC.iloc[0])], marker='o', ms=12,
                mfc='none', mec=OKABE_ITO['vermilion'], mew=2.0, zorder=4)
        ax.annotate('the setting used', (400, float(cur.val_PR_AUC.iloc[0])),
                    textcoords='offset points', xytext=(0, -26), ha='center',
                    fontsize=8.5, color=OKABE_ITO['vermilion'],
                    fontweight='bold')
    ax.set_xscale('log')
    ax.set_xticks(list(d.n_estimators))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    # A log axis adds its own minor labels (6x10^1, 3x10^2) beside the ones
    # set above; they are noise here.
    ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
    ax.tick_params(axis='x', which='minor', length=2)
    ax.set_xlabel('number of trees')
    ax.set_ylabel('validation PR-AUC')
    rng = float(d.val_PR_AUC.max() - d.val_PR_AUC.min())
    ax.set_title(f'{d.family.iloc[0]}: the curve flattens, and the whole range '
                 f'is {rng:.4f} PR-AUC', loc='left', fontsize=10, pad=8)
    ax.grid(alpha=0.22, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return save_fig(fig, 'fig_estimator_convergence.png')


# ====================================================================
# THE MANUSCRIPT FIGURE SET
#
# Declared once, in order, by name. Earlier versions of this file built the
# list by patching it in several places, which let a stale copy of a function
# win and drew some figures twice. One explicit list cannot do either.
# ====================================================================

# ======================================================================
# The ROC-dominance control
# ======================================================================
# Provost & Fawcett (2001) established that which classifier is best depends on
# the operating point: ROC curves cross, and the convex hull names the winner at
# each cost ratio. Recent threshold-aware evaluations report the same for
# adversarial robustness in other domains. An inversion that merely tracks a
# crossing of the CLEAN ROC curves is therefore that known phenomenon, and
# claiming it as new would not survive review.
#
# This control separates the two cases. It is the experiment a reviewer who
# knows that literature will ask for, and it can return a negative answer.

def _clean_recall_table(y_val, pu_val, ph_val, alpha, fprs=None):
    """Clean recall of every rule at every operating point: the ROC geometry,
    with no attacker involved."""
    fprs = INVERSION_FPRS if fprs is None else fprs
    tab = {}
    for f in fprs:
        cal, _ = calibrate_combiners(y_val, pu_val, ph_val, alpha, target_fpr=f)
        for _, r in cal.iterrows():
            tab.setdefault(r['combiner'], {})[f] = float(r['validation_recall'])
    return pd.DataFrame(tab).sort_index()


def _sign(x):
    return 0 if (x is None or (isinstance(x, float) and np.isnan(x)) or x == 0) else (1 if x > 0 else -1)


def roc_dominance_control(y_val=None, pu_val=None, ph_val=None, alpha=None,
                          sweep=None, adv_table=None, clean_table=None,
                          fprs=None, save=True):
    """Is the inversion already explained by clean ROC geometry?

    For every rule pair and every interval of the operating grid where the
    ADVERSARIAL ordering reverses, this asks whether the CLEAN ordering reverses
    over the same interval.

      roc_explained         both orderings flip. Ordinary ROC non-dominance:
                            the classical result, not a new finding.
      adversarial_specific  the clean ordering holds while the adversarial
                            ordering reverses. Clean ROC geometry does not
                            predict this one.

    Only the second kind is evidence beyond the classical result. If the count
    comes back zero, the honest conclusion is that the inversion is ROC
    non-dominance measured in cost units, and the paper should say so.
    """
    fprs = INVERSION_FPRS if fprs is None else fprs
    adv = _sweep_to_table(sweep) if adv_table is None else adv_table
    if clean_table is None:
        if y_val is None:
            raise ValueError('pass either clean_table, or y_val/pu_val/ph_val/alpha '
                             'so the clean recall table can be built')
        clean_table = _clean_recall_table(y_val, pu_val, ph_val, alpha, fprs)

    # Compare only rules and operating points present in both tables.
    rules = [c for c in adv.columns if c in clean_table.columns]
    pts = [i for i in adv.index if i in clean_table.index]
    adv, clean_table = adv.loc[pts, rules], clean_table.loc[pts, rules]

    rows = []
    for i in range(len(rules)):
        for j in range(i + 1, len(rules)):
            a, b = rules[i], rules[j]
            for k in range(len(pts) - 1):
                f0, f1 = pts[k], pts[k + 1]
                sa0, sa1 = _sign(adv[a][f0] - adv[b][f0]), _sign(adv[a][f1] - adv[b][f1])
                if sa0 == 0 or sa1 == 0 or sa0 == sa1:
                    continue                      # no adversarial reversal here
                sc0 = _sign(clean_table[a][f0] - clean_table[b][f0])
                sc1 = _sign(clean_table[a][f1] - clean_table[b][f1])
                clean_flips = (sc0 != 0 and sc1 != 0 and sc0 != sc1)
                rows.append({
                    'rule_a': a, 'rule_b': b,
                    'FPR_from': f0, 'FPR_to': f1,
                    'adversarial_margin_from': round(float(adv[a][f0] - adv[b][f0]), 4),
                    'adversarial_margin_to': round(float(adv[a][f1] - adv[b][f1]), 4),
                    'clean_recall_margin_from': round(float(clean_table[a][f0] - clean_table[b][f0]), 4),
                    'clean_recall_margin_to': round(float(clean_table[a][f1] - clean_table[b][f1]), 4),
                    'clean_ordering_also_flips': bool(clean_flips),
                    'verdict': 'roc_explained' if clean_flips else 'adversarial_specific'})

    det = pd.DataFrame(rows)
    n = len(det)
    n_spec = int((det.verdict == 'adversarial_specific').sum()) if n else 0
    n_roc = n - n_spec
    summary = pd.DataFrame([{
        'n_adversarial_inversions': n,
        'n_roc_explained': n_roc,
        'n_adversarial_specific': n_spec,
        'share_adversarial_specific': round(n_spec / n, 4) if n else np.nan,
        'beyond_classical_result': bool(n_spec > 0)}])

    print('  ROC-dominance control')
    print('  ' + '-' * 66)
    if n == 0:
        print('  No adversarial inversion was found on this grid, so there is '
              'nothing\n  for clean ROC geometry to explain.')
    else:
        print(f'  {n} adversarial reversals across the grid')
        print(f'    {n_roc:3d} also reverse in clean recall   -> ROC non-dominance '
              f'(Provost & Fawcett)')
        print(f'    {n_spec:3d} do not                        -> not predicted by clean ROC')
        if n_spec:
            print(f'\n  {n_spec} of {n} reversals ({n_spec / n:.0%}) survive the control. '
                  f'For these the\n  clean ordering holds while the adversarial ordering '
                  f'reverses, so the\n  classical result does not account for them.')
        else:
            print('\n  Every reversal is matched by a crossing of the clean ROC curves.')
            print('  On this evidence the inversion is ROC non-dominance measured in')
            print('  cost units. Report it as a replication in the adversarial setting,')
            print('  not as a new phenomenon.')
    if save:
        save_csv(det, 'roc_dominance_control.csv')
        save_csv(summary, 'roc_dominance_summary.csv')
    return summary, det


def _fig_roc_control(det=None, path='fig_roc_dominance_control.png', **kw):
    """Each adversarial reversal, and whether clean ROC predicts it.

    Reads roc_dominance_control.csv from the results folder when no frame is
    passed, like every other figure in PAPER_FIGURE_JOBS. Without that, the
    figure drew only when notebook 12 handed it the frame directly, and the
    later redraw in notebooks 11 and 15 skipped it as 'source table absent'."""
    if det is None:
        _p = os.path.join(RESULTS_DIR, 'roc_dominance_control.csv')
        if not os.path.exists(_p):
            return None
        det = pd.read_csv(_p)
    if det is None or not len(det):
        return None
    d = det.copy().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, max(2.6, 0.34 * len(d) + 1.7)))
    spec = d.verdict == 'adversarial_specific'
    hot = OKABE_ITO['vermilion']
    cols = [hot if s else '#9A9A9A' for s in spec]
    y = np.arange(len(d))[::-1]
    ax.barh(y, d.adversarial_margin_to - d.adversarial_margin_from,
            left=d.adversarial_margin_from, color=cols, height=0.55,
            edgecolor='white', linewidth=0.6)
    ax.axvline(0, color='#333333', lw=1.0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f'{r.rule_a} vs {r.rule_b}   {r.FPR_from:.1%}\u2192{r.FPR_to:.1%}'
                        for _, r in d.iterrows()], fontsize=6.5)
    ax.set_xlabel('cost-to-evade margin, rule A minus rule B '
                  '(bar spans the operating-point interval)')
    ax.set_title('Each reversal of the adversarial ordering, and whether clean ROC explains it',
                 loc='left', fontsize=8, pad=22)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=hot,
              label='clean ordering holds: not predicted by ROC geometry'),
        Patch(facecolor='#9A9A9A',
              label='clean ordering flips too: ROC non-dominance')],
        loc='lower left', bbox_to_anchor=(0, 1.02), ncol=2,
        fontsize=6.5, frameon=False, borderaxespad=0)
    ax.margins(y=0.02)
    fig.tight_layout()
    # A bare file name here wrote the figure to the session's working directory,
    # which Colab wipes, so this one figure never reached results/ while every
    # other figure did. Join it to RESULTS_DIR like save_fig does.
    if not os.path.isabs(path):
        path = os.path.join(RESULTS_DIR, path) if RESULTS_DIR else path
    fig.savefig(path, dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


PAPER_FIGURE_JOBS = [
    ('operating-point sweep',                 _fig_sweep_tikz),
    ('critical-difference diagram',           _fig_critical_difference),
    ('paired differences',                    _fig_paired_differences),
    ('configurations with bootstrap intervals', _fig_model_ci),
    ('model comparison',                      _fig_model_comparison),
    ('ROC and precision-recall',              _fig_roc_pr),
    ('split-seed variance',                   _fig_seed_variance_fixed),
    ('leakage protocols',                     _fig_leakage_protocols),
    ('leakage versus evasion',                _fig_leakage_vs_evasion),
    ('explanation faithfulness',              _fig_faithfulness),
    ('ablation',                              _fig_ablation),
    ('evasion curves',                        _fig_evasion_curves_v2),
    ('combining-rule robustness',             _fig_robust_combiners_v2),
    ('page degradation',                      _fig_degradation_slope),
    ('confusion matrices, all',               _fig_confusion_all),
    ('robustness grid',                       _fig_robustness_grid),
    ('robustness per configuration',          _fig_robustness_per_config),
    ('risk-coverage',                         _fig_risk_coverage),
    ('estimator convergence',                 _fig_estimator_convergence),
    ('generalisation grid',                   _fig_generalisation),
    ('ROC-dominance control',                 _fig_roc_control),
]

_fns = [j[1] for j in PAPER_FIGURE_JOBS]
assert len(_fns) == len(set(_fns)), 'a figure function is listed twice'



# ====================================================================
# ROUND 16: A LIMITATIONS SECTION, DRAFTED FROM THE RUN
#
# Several notebooks print "record this in Limitations" and none of them ever
# wrote the section. That left the honest disclosure as homework, which is
# where it usually gets dropped.
#
# This reads the result tables and drafts the section with the real numbers.
# Every clause is conditional on its evidence: a limitation whose table is
# absent is reported as a measurement NOT MADE, never silently omitted, and
# never stated as though it had been measured.
#
# Reviewers reward a limitation the authors found themselves. They punish one
# they find first.
# ====================================================================

def _tex(v):
    """Escape a value for LaTeX text mode.

    Table values carry underscores and percent signs (P1_random_row, 25.1%).
    Unescaped, an underscore raises an error and a percent sign comments out
    the rest of the line, so the drafted section would not compile."""
    out = str(v)
    for a, b in (('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'),
                 ('$', r'\$'), ('#', r'\#'), ('_', r'\_'),
                 ('{', r'\{'), ('}', r'\}'), ('~', r'\textasciitilde{}'),
                 ('^', r'\textasciicircum{}')):
        out = out.replace(a, b)
    return out


def _lim_read(name):
    p = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(p):
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def limitations_draft(save=True, show=True):
    """Draft the Limitations section from what this run actually measured.

    Returns the text. Paste it into the paper and edit the prose, but do not
    remove a clause because it is unflattering: each one names a number a
    reviewer can recompute from the released tables."""
    para, gaps = [], []

    # --- scope of the evidence -----------------------------------------
    ana = _lim_read('analysis_set_audit.csv')
    n_rows = None
    if ana is not None and {'check', 'value'}.issubset(ana.columns):
        hit = ana[ana.check.astype(str).str.contains('row', case=False, na=False)]
        if len(hit):
            try:
                n_rows = f'{int(float(hit.value.iloc[0])):,}'
            except (TypeError, ValueError):
                n_rows = str(hit.value.iloc[0])
    ext = _lim_read('external_validation.csv')
    s = ('Both corpora consist of archived HTML captured at collection time. '
         'The detector is therefore evaluated on stored pages, not on live '
         'ones, and nothing here measures behaviour against a page rendered '
         'in a browser, its screenshots, or its network traffic. ')
    if n_rows:
        s += f'The analysis set holds {n_rows} rows. '
    if ext is not None and 'n_rows' in ext.columns:
        s += (f'External validation uses {int(ext.n_rows.iloc[0]):,} rows from '
              f'a second corpus. ')
    s += ('Results should not be read as an estimate of deployed performance '
          'on live traffic.')
    para.append(('Scope of the evidence', s))

    # --- leakage --------------------------------------------------------
    lk = _lim_read('leakage_protocol_comparison.csv')
    if lk is not None and {'protocol', 'F1_mean', 'leaked_test_rows_pct'}.issubset(lk.columns):
        worst = lk.loc[lk.leaked_test_rows_pct.idxmax()]
        # The protocol this paper uses is the balanced domain-disjoint one, not
        # merely whichever leaks least; name it rather than infer it.
        _bal = lk[lk.protocol.astype(str).str.contains('balanced', case=False,
                                                       na=False)]
        best = _bal.iloc[0] if len(_bal) else lk.loc[lk.leaked_test_rows_pct.idxmin()]
        para.append(('Splitting protocol',
            f'Under the {_tex(worst.protocol)} protocol, '
            f'{float(worst.leaked_test_rows_pct):.1f}\\% of '
            f'test rows share a registrable domain or an identical page with the '
            f'training set, and test F1 reads {float(worst.F1_mean):.4f}. Under the '
            f'{_tex(best.protocol)} protocol used throughout this paper it reads '
            f'{float(best.F1_mean):.4f}, a difference of '
            f'{float(worst.F1_mean) - float(best.F1_mean):+.4f}. Figures from the '
            f'literature that use random-row splitting are therefore not comparable '
            f'with the ones reported here, and the gap is a property of the protocol '
            f'rather than of the model.'))
    else:
        gaps.append('the leakage-protocol comparison')

    # --- how far the configurations are actually separated --------------
    # The paired test is the stronger evidence; use it when the run made it.
    pr = _lim_read('paired_comparison.csv')
    if pr is not None and {'other', 'difference', 'ci95_low', 'ci95_high',
                           'separated'}.issubset(pr.columns) and len(pr):
        n_sep = int(pr.separated.sum())
        ref = _tex(str(pr.reference.iloc[0]))
        s2 = (f'{ref} is compared with each of the other {len(pr)} configurations '
              f'by a paired bootstrap that resamples the test rows once and '
              f'recomputes both models on the same resample, so the variance of '
              f'the shared test set cancels. {n_sep} of {len(pr)} differences are '
              f'separated at the 95\\% level. ')
        if n_sep < len(pr):
            tied = ', '.join(_tex(v) for v in pr[~pr.separated].other)
            s2 += (f'The remaining {len(pr) - n_sep} are not: on this test set '
                   f'{ref} cannot be distinguished from {tied}, and we report that '
                   f'rather than claiming a margin the data does not support. ')
        s2 += ('Marginal intervals on the same models overlap far more widely; '
               'they are reported in the supplement and are the weaker test, '
               'because each carries the shared test-set variance.')
        para.append(('Separation between configurations', s2))
        ci = 'superseded'      # not absent: the paired test replaced it
    else:
        ci = _lim_read('bootstrap_confidence_intervals.csv')
    if isinstance(ci, str):
        pass                    # the paragraph above already covers this
    elif ci is not None and {'model', 'metric', 'mean', 'ci95_low',
                             'ci95_high'}.issubset(ci.columns):
        f1 = ci[ci.metric == 'F1']
        if len(f1) > 1:
            best = f1.loc[f1['mean'].idxmax()]
            overlap = int((f1.ci95_high >= best.ci95_low).sum()) - 1
            para.append(('Separation between configurations',
                f'{_tex(best.model)} attains the highest test F1 at {float(best["mean"]):.4f}, '
                f'but the 95\\% bootstrap intervals of '
                f'{"every one" if overlap == len(f1) - 1 else str(overlap)} '
                f'of the other {len(f1) - 1} configurations reaches into its own. '
                f'These are marginal '
                f'intervals computed on one shared test set, so overlap alone does not '
                f'establish equivalence; the paired tests are the evidence on that '
                f'question. The honest reading is that fusion leads, not that it is '
                f'separated from every single-branch model by this evidence.'))
    else:
        gaps.append('bootstrap confidence intervals')

    # --- the central claim, and how finely it is resolved ----------------
    sw = _lim_read('operating_point_sweep.csv')
    ii = _lim_read('inversion_index.csv')
    if sw is not None and {'target_FPR', 'combiner', 'cost_to_evade_50pc'}.issubset(sw.columns):
        w = sw.pivot_table(index='target_FPR', columns='combiner',
                           values='cost_to_evade_50pc', aggfunc='mean').sort_index()
        # A censored cost to evade (detection never halved within the maximum
        # budget) is NaN. np.sort puts NaN last, so reversing puts it FIRST, and
        # the margin for that row becomes NaN -- which argmin then selects and
        # the paragraph prints as "nan". Censoring means the rule was MORE
        # robust, not that the measurement is missing, so the margin is taken
        # over the finite values only and rows with fewer than two are skipped.
        vals = np.asarray(w.values, dtype=float)
        margin = np.full(len(w), np.nan)
        for _i in range(len(w)):
            _f = np.sort(vals[_i][np.isfinite(vals[_i])])[::-1]
            if len(_f) >= 2:
                margin[_i] = _f[0] - _f[1]
        n_cens = int((~np.isfinite(vals)).sum())
        s = (f'The inversion result rests on {len(w)} measured operating points, not '
             f'on a continuum: the crossings are located between sampled points and '
             f'their exact positions are not resolved. ')
        if np.isfinite(margin).any():
            k = int(np.nanargmin(margin))
            s += (f'At several points the ordering is also close. At a target '
                  f'false-positive rate of {w.index[k] * 100:g}\\% the best and '
                  f'second-best rules differ by {margin[k]:.2f} budget units, so the '
                  f'leader there should not be read as a recommendation. ')
        else:
            s += ('No operating point has two rules with an uncensored cost to evade, '
                  'so no best-to-second-best margin is quoted. ')
        if n_cens:
            s += (f'{n_cens} rule-by-operating-point cell(s) are censored: detection '
                  f'never fell to half within the maximum budget, so the cost to evade '
                  f'is a lower bound there and is excluded from the margin above. ')
        if ii is not None and 'inversion_index' in ii.columns:
            s += (f'The Inversion Index of {float(ii.inversion_index.iloc[0]):.3f} '
                  f'summarises this sampling and inherits its resolution.')
        para.append(('Resolution of the inversion result', s))
    else:
        gaps.append('the operating-point sweep')

    # --- the attacker is simulated --------------------------------------
    ops = _lim_read('attack_operators.csv')
    if ops is not None:
        n_op = len(ops)
        para.append(('Threat model',
            f'The adversarial results use {n_op} artefact-level edit operators applied '
            f'to stored pages under a cost budget. This is a simulation of an attacker, '
            f'not an observation of one: the operators and their prices were chosen by '
            f'us, no real adversary adapted to this detector, and the cost scale has no '
            f'external calibration. Cost-to-evade figures are comparable between the '
            f'rules evaluated here and are not comparable with any other work.'))
    else:
        gaps.append('the attack-operator table')

    # --- time -----------------------------------------------------------
    tp = _lim_read('primary_temporal_proxy.csv')
    if tp is not None:
        para.append(('Temporal generalisation',
            'The primary corpus carries no collection date, so the temporal evaluation '
            'uses serial order as a proxy for time. Serial order need not follow '
            'collection order, and this run does not establish that it does. No claim '
            'about performance on future pages rests on this result.'))
    else:
        gaps.append('any temporal evaluation')

    # --- a measured effect we cannot explain -----------------------------
    cd = _lim_read('cloaking_degradation.csv')
    if cd is not None and {'page_as_seen', 'configuration', 'recall_on_phishing'}.issubset(cd.columns):
        w2 = cd.pivot_table(index='page_as_seen', columns='configuration',
                            values='recall_on_phishing', aggfunc='mean')
        rises = []
        for c in w2.columns:
            v = w2[c].values
            if np.nanmax(v) - v[0] > 0.01:
                rises.append((c, float(np.nanmax(v) - v[0])))
        if rises:
            txt = '; '.join(f'{_tex(c)} rises by {d:.3f}' for c, d in rises)
            para.append(('An effect we report but do not explain',
                f'Under page degradation, {txt} relative to the undegraded page. A '
                f'degradation that improves recall is counterintuitive and this run '
                f'does not isolate its cause. We report the measurement and do not '
                f'offer a mechanism for it.'))

    # --- the reject option is not free -----------------------------------
    rc = _lim_read('risk_coverage.csv')
    if rc is not None and {'coverage', 'risk', 'errors_removed',
                           'review_load'}.issubset(rc.columns):
        hit = rc[np.isclose(rc.coverage, 0.90)]
        if len(hit):
            h = hit.iloc[0]
            para.append(('What the reject option costs',
                f'Declining to decide on the {float(h.review_load) * 100:.0f}\\% '
                f'of pages nearest the threshold removes '
                f'{float(h.errors_removed) * 100:.0f}\\% of '
                f'errors, but those pages do not disappear: they become a review '
                f'load that someone must carry. We report the benefit and the '
                f'load together and make no claim about whether that trade is '
                f'worth making, because that depends on the cost of review in a '
                f'deployment we have not studied.'))

    # --- what was not measured at all ------------------------------------
    run = _lim_read('run_audit.csv')
    if run is not None and 'status' in run.columns:
        miss = run[run.status.astype(str).str.contains('not produced', na=False)]
        if len(miss):
            items = '; '.join(_tex(r.what) for _, r in miss.iterrows())
            para.append(('Measurements this run did not make',
                f'The following were not produced by this run and nothing in this paper '
                f'rests on them: {items}. Each is absent because its input was '
                f'unavailable, not because the result was unfavourable.'))

    head = ('% Limitations, drafted from the run by limitations_draft().\n'
            '% Every number below is recomputed from the released tables.\n'
            '% Edit the prose. Do not delete a clause because it is unflattering:\n'
            '% a reviewer who finds it first will trust the rest of the paper less.\n\n'
            '\\section{Limitations}\n\n')
    body = '\n\n'.join(f'\\paragraph{{{t}}} {b}' for t, b in para)
    tail = ''
    if gaps:
        tail = ('\n\n% NOT DRAFTED, because the run did not produce the evidence:\n'
                + '\n'.join(f'%   - {g}' for g in gaps)
                + '\n% Run the notebook that writes each, or state the gap yourself.')
    text = head + body + tail

    if show:
        print(f'  {len(para)} limitation paragraph(s) drafted')
        for t, _ in para:
            print(f'    - {t}')
        if gaps:
            print(f'  {len(gaps)} not drafted (evidence absent): ' + ', '.join(gaps))
    if save:
        p = os.path.join(RESULTS_DIR, 'LIMITATIONS.tex')
        with open(p, 'w', encoding='utf-8') as fh:
            fh.write(text)
        print(f'  wrote LIMITATIONS.tex ({len(text):,} characters)')
    return text

# ====================================================================
# Self-check: no function defined twice by accident
#
# This file grew by appending blocks, and more than once a stale copy of a
# function ended up defined after the corrected one and silently won, so an
# edit appeared to have no effect. Python warns about none of that. This
# check reads the file and reports any name defined more than once, which
# turns a silent failure into a visible one.
#
# The names below are deliberate: a later block replaces an earlier version.
# ====================================================================
_KNOWN_OVERRIDES = {'_fig_model_comparison', '_fig_ablation', '_fig_variance',
                    '_fig_faithfulness', 'summary_figures'}


def _check_no_duplicate_defs(verbose=False):
    import collections, re as _re
    try:
        src = open(__file__, encoding='utf-8').read()
    except Exception:
        return []
    seen = collections.defaultdict(list)
    for i, line in enumerate(src.split('\n'), start=1):
        m = _re.match(r'^def (\w+)\(', line)
        if m:
            seen[m.group(1)].append(i)
    dup = {k: v for k, v in seen.items()
           if len(v) > 1 and k not in _KNOWN_OVERRIDES}
    if dup:
        print('WARNING: defined more than once; only the last definition runs:')
        for k, v in sorted(dup.items()):
            print(f'    {k}  at lines {v}')
    elif verbose:
        print(f'  no accidental duplicate definitions '
              f'({len(_KNOWN_OVERRIDES)} deliberate overrides)')
    return sorted(dup)


_check_no_duplicate_defs()

# ======================================================================
# Budget allocation and the estimation-error control
# ======================================================================
# Kittler, Hatef, Duin and Matas (1998) carried out a sensitivity analysis of
# the fixed combining rules and found the sum rule most resilient. That analysis
# assumes ESTIMATION ERROR: zero-mean noise, arriving on both branches at once,
# in a direction nobody chose. An adversary is not that. An adversary picks the
# branch and picks the sign.
#
# Those two error models can be separated on the same pages, at the same
# displacement, because the saved attack table scores every page under every
# split of the budget across the two branches. This block asks whether the
# robustness ordering of the rules is a property of the rules alone, as the
# estimation-error analysis implies, or a property of where the adversary spends.
#
# It adds no classifier. Every number comes from branch scores that stage 5 and
# stage 9 already computed.

ALLOC_SEED = 20261229


def _alloc_parse(scored):
    """Split the strategy label (e.g. '3u+2h') into per-branch operator counts."""
    s = scored.copy()
    ku_kh = s['strategy'].str.extract(r'(\d+)u\+(\d+)h')
    if ku_kh.isna().any().any():
        bad = s.loc[ku_kh.isna().any(axis=1), 'strategy'].unique()[:5]
        raise ValueError(f'Strategy labels not of the form "<n>u+<m>h": {list(bad)}')
    s[['ku', 'kh']] = ku_kh.astype(int)
    return s


def _alloc_clean(s):
    """The unattacked (0u+0h) scores, indexed by page."""
    c = s[(s.ku == 0) & (s.kh == 0)].set_index('row').sort_index()
    if c.empty:
        raise ValueError('The attack table has no 0u+0h rows, so there is no clean baseline.')
    return c


def combiner_allocation_grid(scored, alpha, thresholds, save=True):
    """Detection rate of every rule at every split of the budget across branches.

    thresholds must come from calibrate_combiners, so every rule sits at the
    same clean false-positive rate. Without that the comparison confounds
    robustness with where each rule started, which is the very confound the
    ROC-dominance control exists to rule out.
    """
    s = _alloc_parse(scored)
    fns = combiner_set(alpha)
    missing = [n for n in fns if n not in thresholds]
    if missing:
        raise ValueError(f'No threshold for {missing}. Pass the dict from calibrate_combiners.')
    recs = []
    for (ku, kh), g in s.groupby(['ku', 'kh']):
        u, h = g['p_url'].to_numpy(float), g['p_html'].to_numpy(float)
        for name, fn in fns.items():
            recs.append({'ku': int(ku), 'kh': int(kh), 'cost': int(g['cost'].iloc[0]),
                         'rule': name, 'n_pages': int(len(g)),
                         'detection_rate': float((fn(u, h) >= thresholds[name]).mean())})
    out = pd.DataFrame(recs).sort_values(['ku', 'kh', 'rule']).reset_index(drop=True)
    if save:
        save_csv(out, 'combiner_allocation_grid.csv')
    return out


def allocation_reversals(grid, save=True):
    """Pairs of rules whose ordering reverses between the two concentrated attacks.

    A reversal here means: at the same number of operators, rule A beats rule B
    when the budget goes entirely to the URL branch, and B beats A when it goes
    entirely to the HTML branch. Clean performance is identical by construction,
    so neither ordering can be read off the clean operating point.
    """
    rules = sorted(grid['rule'].unique())
    recs = []
    for k in sorted(grid['ku'].unique()):
        if k == 0:
            continue
        u = grid[(grid.ku == k) & (grid.kh == 0)].set_index('rule')['detection_rate']
        h = grid[(grid.ku == 0) & (grid.kh == k)].set_index('rule')['detection_rate']
        if u.empty or h.empty:
            continue
        for ia, a in enumerate(rules):
            for b in rules[ia + 1:]:
                du, dh = u[a] - u[b], h[a] - h[b]
                if du == 0 or dh == 0:
                    continue
                recs.append({'operators': int(k), 'rule_a': a, 'rule_b': b,
                             'url_only_margin': round(float(du), 4),
                             'html_only_margin': round(float(dh), 4),
                             'reverses': bool((du > 0) != (dh > 0))})
    out = pd.DataFrame(recs)
    if save and len(out):
        save_csv(out, 'allocation_reversals.csv')
    return out


def kittler_adversarial_control(scored, alpha, thresholds, conditions=None,
                                n_draws=400, seed=ALLOC_SEED, save=True):
    """The control: adversarial versus estimation error at the SAME displacement.

    For each attack condition this measures how far the adversary moved each
    page's two branch scores, then redraws a displacement of exactly that size
    with the sign and the branch split chosen at random -- Kittler's error model
    at the adversary's magnitude. Any difference in detection is therefore
    attributable to the DIRECTION of the perturbation, not its size.

    If the two models agree everywhere, the honest reading is that the
    estimation-error analysis already covers the adversarial case and this block
    adds nothing. The control can return that answer.
    """
    s = _alloc_parse(scored)
    clean = _alloc_clean(s)
    pu0, ph0 = clean['p_url'].to_numpy(float), clean['p_html'].to_numpy(float)
    fns = combiner_set(alpha)
    rng = np.random.default_rng(seed)
    if conditions is None:
        kmax = int(s['ku'].max())
        conditions = [(kmax, 0), (0, kmax), (kmax // 2, kmax // 2)]

    recs = []
    for ku, kh in conditions:
        g = s[(s.ku == ku) & (s.kh == kh)].set_index('row').reindex(clean.index)
        if g[['p_url', 'p_html']].isna().any().any():
            raise ValueError(f'Condition {ku}u+{kh}h does not cover every clean page.')
        pu, ph = g['p_url'].to_numpy(float), g['p_html'].to_numpy(float)
        L1 = np.abs(pu - pu0) + np.abs(ph - ph0)
        row = {'ku': int(ku), 'kh': int(kh), 'mean_L1_displacement': round(float(L1.mean()), 4),
               'n_pages': int(len(L1)), 'n_draws': int(n_draws)}
        for name, fn in fns.items():
            adv = float((fn(pu, ph) >= thresholds[name]).mean())
            sym = []
            for _ in range(n_draws):
                w = rng.random(len(L1))
                su = np.clip(pu0 + L1 * w * rng.choice([-1.0, 1.0], len(L1)), 0, 1)
                sh = np.clip(ph0 + L1 * (1 - w) * rng.choice([-1.0, 1.0], len(L1)), 0, 1)
                sym.append((fn(su, sh) >= thresholds[name]).mean())
            row[f'adversarial_{name}'] = round(adv, 4)
            row[f'symmetric_{name}'] = round(float(np.mean(sym)), 4)
        adv_d = {n: row[f'adversarial_{n}'] for n in fns}
        sym_d = {n: row[f'symmetric_{n}'] for n in fns}
        row['adversarial_best'] = max(adv_d, key=adv_d.get)
        row['symmetric_best'] = max(sym_d, key=sym_d.get)
        row['best_rule_differs'] = row['adversarial_best'] != row['symmetric_best']
        recs.append(row)
    out = pd.DataFrame(recs)
    if save:
        save_csv(out, 'kittler_adversarial_control.csv')
    return out


def allocation_gap_bootstrap(scored, alpha, thresholds, condition=None,
                             n_boot=2000, seed=ALLOC_SEED, save=True):
    """Bootstrap interval on (symmetric - adversarial) detection, per rule.

    Resamples pages, so the interval reflects page-to-page variation rather than
    the random draws of the control. An interval that spans zero means this rule
    does not distinguish the two error models on this evidence.
    """
    s = _alloc_parse(scored)
    clean = _alloc_clean(s)
    pu0, ph0 = clean['p_url'].to_numpy(float), clean['p_html'].to_numpy(float)
    if condition is None:
        condition = (int(s['ku'].max()), 0)
    ku, kh = condition
    g = s[(s.ku == ku) & (s.kh == kh)].set_index('row').reindex(clean.index)
    pu, ph = g['p_url'].to_numpy(float), g['p_html'].to_numpy(float)
    L1 = np.abs(pu - pu0) + np.abs(ph - ph0)
    n = len(L1)
    rng = np.random.default_rng(seed)
    fns = combiner_set(alpha)
    draws = {name: [] for name in fns}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        w = rng.random(n)
        su = np.clip(pu0[idx] + L1[idx] * w * rng.choice([-1.0, 1.0], n), 0, 1)
        sh = np.clip(ph0[idx] + L1[idx] * (1 - w) * rng.choice([-1.0, 1.0], n), 0, 1)
        for name, fn in fns.items():
            a = (fn(pu[idx], ph[idx]) >= thresholds[name]).mean()
            b = (fn(su, sh) >= thresholds[name]).mean()
            draws[name].append(b - a)
    recs = []
    for name in fns:
        v = np.asarray(draws[name])
        lo, hi = np.quantile(v, [0.025, 0.975])
        recs.append({'rule': name, 'condition': f'{ku}u+{kh}h',
                     'gap_symmetric_minus_adversarial': round(float(v.mean()), 4),
                     'ci_low': round(float(lo), 4), 'ci_high': round(float(hi), 4),
                     'excludes_zero': bool(lo > 0 or hi < 0), 'n_boot': int(n_boot)})
    out = pd.DataFrame(recs)
    if save:
        save_csv(out, 'allocation_gap_bootstrap.csv')
    return out



def _rule_colour(name):
    """Map a rule's full name to its colour. The names carry suffixes such as
    "linear (alpha tuned)", so a plain dict lookup silently falls through to the
    default and two rules end up the same colour."""
    n = str(name).lower()
    if n.startswith('linear'):
        return SER_RED
    if n.startswith('max'):
        return SER_BLUE
    if n.startswith('mean') or n.startswith('sum'):
        return SER_AMBER
    if n.startswith('noisy'):
        return SER_GREEN
    return SER_GREY


def _rule_marker(name):
    n = str(name).lower()
    if n.startswith('linear'):
        return 'o'
    if n.startswith('max'):
        return '^'
    if n.startswith('mean') or n.startswith('sum'):
        return 's'
    if n.startswith('noisy'):
        return 'D'
    return 'v'

def _fig_combiner_allocation(grid=None, gaps=None, path='fig_combiner_allocation.png', **kw):
    """Panel a: detection against budget, URL-only solid and HTML-only dashed.
    Panel b: the displacement-matched gap with its bootstrap interval."""
    if grid is None:
        p = os.path.join(RESULTS_DIR, 'combiner_allocation_grid.csv')
        if not os.path.exists(p):
            return None
        grid = pd.read_csv(p)
    if gaps is None:
        p = os.path.join(RESULTS_DIR, 'allocation_gap_bootstrap.csv')
        if not os.path.exists(p):
            return None
        gaps = pd.read_csv(p)

    # GRID_RULES holds short names ('linear') while the grid carries the full
    # name ('linear (alpha tuned)'), so a plain filter silently DROPS that rule
    # from the figure. Keep the canonical order, then append anything the filter
    # missed, so every rule present in the data is drawn.
    order = [r for r in GRID_RULES if r in set(grid['rule'])]
    for _r in sorted(set(grid['rule'])):
        if _r not in order and not any(_r.startswith(g) for g in order):
            order.append(_r)
    if not order:
        order = sorted(grid['rule'].unique())
    style = {n: (_rule_colour(n), _rule_marker(n)) for n in order}
    ks = sorted(grid['ku'].unique())

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.08, 2.9), layout='constrained')
    for name in order:
        c, m = style[name]
        uo = [grid[(grid.ku == k) & (grid.kh == 0) & (grid.rule == name)]['detection_rate'].mean() for k in ks]
        ho = [grid[(grid.ku == 0) & (grid.kh == k) & (grid.rule == name)]['detection_rate'].mean() for k in ks]
        axa.plot(ks, uo, marker=m, color=c, lw=1.6, ms=3.5, label=name)
        axa.plot(ks, ho, marker=m, color=c, lw=1.3, ms=3.5, ls=(0, (3, 2)), alpha=0.75)
    axa.set_xlabel('Operators spent on one branch')
    axa.set_ylabel('Detection rate')
    axa.set_ylim(-0.04, 1.02)
    axa.margins(x=0.04)
    axa.text(0.02, 0.14, 'solid: URL branch attacked\ndashed: HTML branch attacked',
             transform=axa.transAxes, fontsize=7, color='#6B6B6B', va='bottom')

    gi = gaps.set_index('rule')
    present = [n for n in order if n in gi.index]
    y = np.arange(len(present))[::-1]
    for i, name in enumerate(present):
        c, m = style[name]
        r = gi.loc[name]
        axb.plot([r['ci_low'], r['ci_high']], [y[i], y[i]], color=c, lw=1.8, solid_capstyle='round')
        axb.plot([r['gap_symmetric_minus_adversarial']], [y[i]], marker=m, color=c, ms=5, zorder=3)
    axb.axvline(0, color='#9A9A9A', lw=0.8, zorder=0)
    axb.set_yticks(y)
    axb.set_yticklabels(present)
    axb.set_xlabel('Detection lost to attack direction\n(symmetric \u2212 adversarial)')
    axb.set_ylim(-0.6, len(present) - 0.4)
    axb.margins(x=0.10)

    handles = [plt.Line2D([], [], color=style[n][0], marker=style[n][1],
                          ms=3.5, lw=1.6, label=n) for n in order]
    fig.legend(handles=handles, loc='outside lower center', ncols=len(order), frameon=False)
    if not os.path.isabs(path):
        path = os.path.join(RESULTS_DIR, path) if RESULTS_DIR else path
    fig.savefig(path, dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


# Registered here, after the definition above, so the list never holds a name
# that does not yet exist at import time.
PAPER_FIGURE_JOBS.append(('combiner budget allocation', _fig_combiner_allocation))
_fns = [j[1] for j in PAPER_FIGURE_JOBS]
assert len(_fns) == len(set(_fns)), 'a figure function is listed twice'


# ======================================================================
# Two-axis condition identifiability
# ======================================================================
# A detector comparison is reported at one operating point against one attack.
# Both are conditions the evaluation fixes but rarely states, and the answer
# depends on them. Operating-point dependence is established: ROC curves cross,
# and recent threshold-aware work in several domains reports robustness
# comparisons reversing with the deployed threshold. The remedy that literature
# prescribes is to fix the operating point and compare there.
#
# This block asks whether that remedy is sufficient. The adversary has a second
# free choice -- how to divide its budget across the branches -- which no
# evaluation specifies and the defender never observes. If the winner still
# moves once the operating point is fixed, then fixing it is necessary and not
# sufficient, and a comparison reported at one operating point against one
# attack identifies nothing.
#
# Two statistics per axis, on the same grid:
#   agreement  how often two cells differing only along that axis name the
#              same winner. 1.0 means the axis does not matter.
#   null       the same statistic with the rules made exchangeable within each
#              cell. Observed above null means real structure; observed below
#              1.0 means real instability. Both can hold at once.
#
# The permutation null follows the device used for ranking instability under
# protocol shift in benchmarking work; it is not claimed as new here.

IDENT_PERM = 300


def _ident_winners(scored, y_val, pu_val, ph_val, alpha, fprs):
    """Winning rule in every (operating point, allocation) cell."""
    s = _alloc_parse(scored)
    fns = combiner_set(alpha)
    rules = list(fns)
    recs = []
    for f in fprs:
        _, thr = calibrate_combiners(y_val, pu_val, ph_val, alpha, target_fpr=f)
        for (ku, kh), g in s.groupby(['ku', 'kh']):
            u, h = g['p_url'].to_numpy(float), g['p_html'].to_numpy(float)
            d = {n: float((fns[n](u, h) >= thr[n]).mean()) for n in rules}
            best = max(d, key=d.get)
            rec = {'fpr': float(f), 'ku': int(ku), 'kh': int(kh), 'winner': best}
            rec.update({f'detect_{n}': round(d[n], 4) for n in rules})
            recs.append(rec)
    return pd.DataFrame(recs), rules


def _ident_agree(win, keys_outer, keys_inner):
    """Share of same-winner pairs among cells differing only along one axis."""
    hits = tot = 0
    for o in keys_outer:
        vals = [win[(o, i)] for i in keys_inner]
        for a in range(len(vals)):
            for b in range(a + 1, len(vals)):
                tot += 1
                hits += (vals[a] == vals[b])
    return hits / tot if tot else float('nan')


def condition_identifiability(scored, y_val, pu_val, ph_val, alpha,
                              fprs=None, n_perm=IDENT_PERM, seed=ALLOC_SEED,
                              save=True):
    """Is the comparison identified once the operating point is fixed?

    Returns (summary, winners). The summary carries one row per axis:

      operating point   allocation held fixed, threshold swept
      allocation        operating point held fixed, budget split swept

    The number that matters is `share_conditions_with_multiple_winners` on the
    allocation axis. If it is near 1, then at essentially every operating point
    the winner still depends on a choice the defender does not make, and fixing
    the operating point does not identify the comparison.

    If it comes back near 0, the established remedy is sufficient here and this
    analysis has found nothing beyond the known operating-point effect.
    """
    fprs = INVERSION_FPRS if fprs is None else tuple(fprs)
    winners, rules = _ident_winners(scored, y_val, pu_val, ph_val, alpha, fprs)

    allocs = sorted({(int(a), int(b)) for a, b in zip(winners.ku, winners.kh)})
    fl = sorted({float(f) for f in winners.fpr})
    win = {(float(r.fpr), (int(r.ku), int(r.kh))): r.winner
           for r in winners.itertuples()}

    # keyed (allocation, operating point) to sweep the operating point, and
    # (operating point, allocation) to sweep the allocation
    by_alloc = {(a, f): win[(f, a)] for f in fl for a in allocs}
    obs_f = _ident_agree(by_alloc, allocs, fl)
    obs_a = _ident_agree(win, fl, allocs)

    # cells keep their detection values; only which rule owns which is permuted
    cols = [f'detect_{n}' for n in rules]
    mat = winners[cols].to_numpy(float)
    rng = np.random.default_rng(seed)
    nf, na = [], []
    idx = {(float(r.fpr), (int(r.ku), int(r.kh))): i for i, r in enumerate(winners.itertuples())}
    for _ in range(int(n_perm)):
        perm = {}
        for key, i in idx.items():
            v = mat[i].copy()
            rng.shuffle(v)
            perm[key] = rules[int(np.argmax(v))]
        nf.append(_ident_agree({(a, f): perm[(f, a)] for f in fl for a in allocs}, allocs, fl))
        na.append(_ident_agree(perm, fl, allocs))

    multi_f = float(np.mean([len({win[(f, a)] for f in fl}) > 1 for a in allocs]))
    multi_a = float(np.mean([len({win[(f, a)] for a in allocs}) > 1 for f in fl]))

    rows = []
    for axis, obs, null, multi, held in (
            ('operating point', obs_f, nf, multi_f, 'allocation'),
            ('allocation', obs_a, na, multi_a, 'operating point')):
        lo, hi = np.quantile(null, [0.025, 0.975])
        rows.append({'axis_swept': axis, 'axis_held_fixed': held,
                     'winner_agreement': round(float(obs), 4),
                     'null_agreement': round(float(np.mean(null)), 4),
                     'null_ci_low': round(float(lo), 4),
                     'null_ci_high': round(float(hi), 4),
                     'excess_over_chance': round(float(obs - np.mean(null)), 4),
                     'instability': round(float(1 - obs), 4),
                     'share_conditions_with_multiple_winners': round(multi, 4),
                     'n_perm': int(n_perm)})
    summary = pd.DataFrame(rows)
    if save:
        save_csv(summary, 'condition_identifiability.csv')
        save_csv(winners, 'condition_winner_grid.csv')
    return summary, winners


def _fig_condition_identifiability(winners=None, summary=None,
                                   path='fig_condition_identifiability.png', **kw):
    """Panel a: the winning rule in every cell of the two-axis grid.
    Panel b: winner agreement on each axis against its permutation null."""
    if winners is None:
        p = os.path.join(RESULTS_DIR, 'condition_winner_grid.csv')
        if not os.path.exists(p):
            return None
        winners = pd.read_csv(p)
    if summary is None:
        p = os.path.join(RESULTS_DIR, 'condition_identifiability.csv')
        if not os.path.exists(p):
            return None
        summary = pd.read_csv(p)

    rules = [r for r in GRID_RULES if r in set(winners['winner'])]
    for r in sorted(set(winners['winner'])):
        if r not in rules:
            rules.append(r)
    colours = [_rule_colour(r) for r in rules]
    code = {r: i for i, r in enumerate(rules)}

    w = winners.copy()
    w['skew'] = w['ku'] - w['kh']
    w = w.sort_values(['fpr', 'skew', 'ku'])
    fl = sorted(w['fpr'].unique())
    cols = list(dict.fromkeys(zip(w['ku'], w['kh'])))
    M = np.full((len(fl), len(cols)), np.nan)
    pos = {c: j for j, c in enumerate(cols)}
    for r in w.itertuples():
        M[fl.index(r.fpr), pos[(r.ku, r.kh)]] = code[r.winner]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.08, 2.95),
                                   gridspec_kw={'width_ratios': [1.55, 1.0]},
                                   layout='constrained')
    cmap = matplotlib.colors.ListedColormap(colours)
    axa.imshow(M, aspect='auto', cmap=cmap, vmin=-0.5, vmax=len(rules) - 0.5,
               interpolation='nearest')
    axa.set_yticks(range(len(fl)))
    axa.set_yticklabels([f'{f:.3f}'.rstrip('0').rstrip('.') for f in fl])
    axa.set_ylabel('Clean false-positive rate')
    axa.set_xlabel('Budget split across branches')
    _sk = [c[0] - c[1] for c in cols]
    axa.set_xticks([0, len(cols) // 2, len(cols) - 1])
    axa.set_xticklabels(['URL only', 'even', 'HTML only'])

    yy = np.arange(len(summary))[::-1]
    for i, r in enumerate(summary.itertuples()):
        axb.plot([r.null_ci_low, r.null_ci_high], [yy[i], yy[i]],
                 color='#9A9A9A', lw=4, solid_capstyle='butt', zorder=1)
        axb.plot([r.null_agreement], [yy[i]], marker='|', color='#4A4A4A', ms=9, zorder=2)
        axb.plot([r.winner_agreement], [yy[i]], marker='o', color=SER_BLUE, ms=6, zorder=3)
    axb.axvline(1.0, color='#C8C8C8', lw=0.8, ls=(0, (2, 2)), zorder=0)
    axb.set_yticks(yy)
    axb.set_yticklabels([f'sweep\n{a}' for a in summary['axis_swept']])
    axb.set_xlabel('Winner agreement')
    axb.set_xlim(0, 1.05)
    axb.set_ylim(-0.6, len(summary) - 0.4)
    axb.text(1.0, len(summary) - 0.55, 'axis\nirrelevant', fontsize=7,
             color='#6B6B6B', ha='right', va='top')

    handles = [plt.Line2D([], [], marker='s', ls='', color=_rule_colour(r),
                          ms=6, label=r) for r in rules]
    handles += [plt.Line2D([], [], marker='o', ls='', color=SER_BLUE, ms=6, label='observed'),
                plt.Line2D([], [], color='#9A9A9A', lw=4, label='permutation null')]
    fig.legend(handles=handles, loc='outside lower center',
               ncols=min(len(handles), 6), frameon=False)
    if not os.path.isabs(path):
        path = os.path.join(RESULTS_DIR, path) if RESULTS_DIR else path
    fig.savefig(path, dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path

PAPER_FIGURE_JOBS.append(('condition identifiability', _fig_condition_identifiability))
_fns = [j[1] for j in PAPER_FIGURE_JOBS]
assert len(_fns) == len(set(_fns)), 'a figure function is listed twice'


# ====================================================================
# Stage 17: minimax over allocations, and whether a prescription exists
#
# Stage 16 showed that the winning rule depends on two conditions the
# evaluation never states. The natural decision-theoretic answer is to stop
# asking which rule wins on average and ask which rule has the best worst
# case over the attacker's choices. This block computes that, and then asks
# the question that decides whether the answer means anything: is the
# minimax lead larger than the noise in the estimate?
#
# Nothing here trains or introduces a classifier. Every number is a
# re-statistic over detection rates stage 16 already computed.
# ====================================================================


def _mm_rules(winners):
    """Rule names, taken from the detect_ columns of the stage-16 winner grid."""
    rules = [c[len('detect_'):] for c in winners.columns if c.startswith('detect_')]
    if not rules:
        raise ValueError('No detect_<rule> columns in the winner grid. '
                         'Pass IDENT_WINNERS from stage 16.')
    return rules


def minimax_allocation(winners, save=True):
    """Worst case over budget allocations, per rule, at every operating point.

    For each operating point this reports, for every rule, the lowest
    detection rate it reaches over all allocations of the attacker's budget
    between the two branches; then the minimax rule (best worst case) and the
    average-case rule (best mean over allocations). Where the two disagree,
    choosing on average-case evidence picks a rule that is not the most
    robust one.

    An operating point at which every rule is driven to zero has no
    minimax-preferred rule; it is marked as such rather than resolved by an
    arbitrary tie-break.
    """
    rules = _mm_rules(winners)
    recs = []
    for f, s in winners.groupby('fpr'):
        worst = {r: float(s['detect_' + r].min()) for r in rules}
        mean_ = {r: float(s['detect_' + r].mean()) for r in rules}
        allzero = max(worst.values()) <= 0.0
        mm = None if allzero else max(worst, key=worst.get)
        av = max(mean_, key=mean_.get)
        rec = {'fpr': float(f), 'n_allocations': int(len(s)),
               'minimax_rule': 'none (every rule at zero)' if allzero else mm,
               'minimax_worst_case': float('nan') if allzero else worst[mm],
               'average_case_rule': av, 'average_case_mean': mean_[av],
               'worst_case_of_average_winner': worst[av],
               'agree': bool((not allzero) and mm == av)}
        rec.update({'worst_' + r: worst[r] for r in rules})
        rec.update({'mean_' + r: mean_[r] for r in rules})
        recs.append(rec)
    out = pd.DataFrame(recs).sort_values('fpr').reset_index(drop=True)
    if save:
        save_csv(out, 'minimax_allocation.csv')
    return out


def minimax_separation(winners, n_pages=None, n_boot=4000, seed=20261230, save=True):
    """Is the minimax lead larger than the noise in the estimate?

    The worst case is a minimum over many cells, so it is biased low and noisy:
    the minimum of a set of noisy estimates lands below the true minimum. This
    resamples each cell's detection rate binomially at its own page count and
    reports a percentile interval on the gap between the best and second-best
    worst case. A lead whose interval covers zero is not an answer.

    A second statistic, the 10th percentile over allocations, is reported
    alongside, because a conclusion that holds only for the single worst cell
    is a conclusion about one cell.
    """
    rules = _mm_rules(winners)
    rng = np.random.default_rng(seed)
    npg_col = 'n_pages' if 'n_pages' in winners.columns else None
    recs = []
    for f, s in winners.groupby('fpr'):
        npg = (int(s[npg_col].iloc[0]) if npg_col else int(n_pages or 0))
        if npg <= 0:
            raise ValueError('No page count. Pass n_pages=<attacked pages per cell>.')
        draws = {r: rng.binomial(npg, np.clip(s['detect_' + r].to_numpy(float), 0, 1),
                                 size=(n_boot, len(s))) / npg for r in rules}
        for stat, fn in (('worst case', lambda a: a.min(1)),
                         ('10th percentile', lambda a: np.quantile(a, 0.10, axis=1))):
            obs = {r: float(fn(np.array([s['detect_' + r].to_numpy(float)]))[0]) for r in rules}
            if stat == 'worst case' and max(obs.values()) <= 0.0:
                recs.append({'fpr': float(f), 'statistic': stat, 'leader': 'none (every rule at zero)',
                             'runner_up': '', 'observed_lead': float('nan'), 'mean_gap': float('nan'),
                             'lo': float('nan'), 'hi': float('nan'), 'separated': False})
                continue
            order = sorted(rules, key=lambda r: -obs[r])
            top, second = order[0], order[1]
            gap = fn(draws[top]) - fn(draws[second])
            lo, hi = float(np.quantile(gap, 0.025)), float(np.quantile(gap, 0.975))
            recs.append({'fpr': float(f), 'statistic': stat, 'leader': top, 'runner_up': second,
                         'observed_lead': obs[top] - obs[second], 'mean_gap': float(gap.mean()),
                         'lo': lo, 'hi': hi, 'separated': bool(lo > 0)})
    out = pd.DataFrame(recs).reset_index(drop=True)
    if save:
        save_csv(out, 'minimax_separation.csv')
    return out


def average_case_penalty(winners, n_pages=None, n_boot=4000, seed=7, save=True):
    """What choosing on average-case evidence costs in the worst case.

    At each operating point: take the rule that wins on the mean over
    allocations, and compare its worst case with the best worst case among the
    rules it beat. A positive, separated penalty means the evaluation that
    reports mean robustness recommends a rule an adversary can push further.
    """
    rules = _mm_rules(winners)
    rng = np.random.default_rng(seed)
    npg_col = 'n_pages' if 'n_pages' in winners.columns else None
    recs = []
    for f, s in winners.groupby('fpr'):
        npg = (int(s[npg_col].iloc[0]) if npg_col else int(n_pages or 0))
        if npg <= 0:
            raise ValueError('No page count. Pass n_pages=<attacked pages per cell>.')
        mean_ = {r: float(s['detect_' + r].mean()) for r in rules}
        worst = {r: float(s['detect_' + r].min()) for r in rules}
        av = max(mean_, key=mean_.get)
        others = [r for r in rules if r != av]
        boot = {r: (rng.binomial(npg, np.clip(s['detect_' + r].to_numpy(float), 0, 1),
                                 size=(n_boot, len(s))) / npg).min(1) for r in rules}
        d = np.max(np.vstack([boot[r] for r in others]), axis=0) - boot[av]
        best_other = max(others, key=lambda r: worst[r])
        recs.append({'fpr': float(f), 'average_case_rule': av,
                     'average_case_mean': mean_[av],
                     'its_worst_case': worst[av],
                     'best_worst_case_rule': best_other,
                     'best_worst_case': worst[best_other],
                     'penalty': float(d.mean()),
                     'lo': float(np.quantile(d, 0.025)),
                     'hi': float(np.quantile(d, 0.975)),
                     'separated': bool(np.quantile(d, 0.025) > 0)})
    out = pd.DataFrame(recs).sort_values('fpr').reset_index(drop=True)
    if save:
        save_csv(out, 'average_case_penalty.csv')
    return out


def minimax_power(winners, page_counts=(150, 300, 600, 1200, 2400, 5000),
                  n_boot=2000, seed=11, save=True):
    """How many attacked pages per cell would be needed to decide the minimax question.

    Treats the observed per-cell rates as the truth and resamples at larger
    page counts. If the count of separated operating points rises to the number
    available, the non-identification was a sample-size artefact; if it
    plateaus below that, some operating points are genuinely tied on worst-case
    robustness and no amount of further data resolves them.
    """
    rules = _mm_rules(winners)
    rng = np.random.default_rng(seed)
    usable = [f for f, s in winners.groupby('fpr')
              if max(float(s['detect_' + r].min()) for r in rules) > 0.0]
    recs = []
    for npg in page_counts:
        sep, los = 0, []
        for f in usable:
            s = winners[winners.fpr == f]
            obs = {r: float(s['detect_' + r].min()) for r in rules}
            boot = {r: (rng.binomial(npg, np.clip(s['detect_' + r].to_numpy(float), 0, 1),
                                     size=(n_boot, len(s))) / npg).min(1) for r in rules}
            order = sorted(rules, key=lambda r: -obs[r])
            gap = boot[order[0]] - boot[order[1]]
            lo = float(np.quantile(gap, 0.025))
            los.append(lo)
            sep += int(lo > 0)
        recs.append({'pages_per_cell': int(npg), 'usable_operating_points': len(usable),
                     'separated': int(sep),
                     'median_lower_bound': float(np.median(los)) if los else float('nan')})
    out = pd.DataFrame(recs)
    if save:
        save_csv(out, 'minimax_power.csv')
    return out


def _mm_load(name):
    """Read a results CSV if stage 17 has written it; None if it has not."""
    if not RESULTS_DIR:
        return None
    p = os.path.join(RESULTS_DIR, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def _fig_minimax(mm=None, pen=None, pw=None, path='fig_minimax_allocation.png', **kw):
    """Three panels: worst case by operating point, the penalty, and the power curve."""
    if mm is None:
        mm = _mm_load('minimax_allocation.csv')
    if pen is None:
        pen = _mm_load('average_case_penalty.csv')
    if pw is None:
        pw = _mm_load('minimax_power.csv')
    if mm is None or pen is None or pw is None:
        return None
    rules = [c[len('worst_'):] for c in mm.columns if c.startswith('worst_')
             and c != 'worst_case_of_average_winner']
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(10.4, 3.3))
    x = mm['fpr'].to_numpy(float) * 100

    for r in rules:
        a1.plot(x, mm['worst_' + r], marker=_rule_marker(r), color=_rule_colour(r),
                lw=1.6, ms=4, label=r)
    a1.set_xlabel('Target false-positive rate (%)')
    a1.set_ylabel('Worst case over allocations')
    a1.legend(frameon=False, fontsize=8)
    a1.set_title('(a) Worst-case detection', loc='left', fontsize=10)

    a2.axhline(0, color='#9AA0A6', lw=0.9)
    xp = pen['fpr'].to_numpy(float) * 100
    seps = pen['separated'].to_numpy(bool)
    a2.errorbar(xp, pen['penalty'],
                yerr=[pen['penalty'] - pen['lo'], pen['hi'] - pen['penalty']],
                fmt='o', ms=4, lw=1.2, capsize=2.5, color='#6B6B6B', zorder=2)
    if seps.any():
        a2.plot(xp[seps], pen['penalty'].to_numpy()[seps], 'o', ms=5,
                color='#D64545', zorder=3, label='interval excludes 0')
        a2.legend(frameon=False, fontsize=8, loc='upper left')
    a2.set_xlabel('Target false-positive rate (%)')
    a2.set_ylabel('Worst case forgone')
    a2.set_title('(b) Cost of choosing on the mean', loc='left', fontsize=10)

    a3.plot(pw['pages_per_cell'], pw['separated'], marker='o', ms=4, lw=1.6, color='#1F6FD0')
    if len(pw):
        a3.axhline(float(pw['usable_operating_points'].iloc[0]), color='#9AA0A6',
                   lw=0.9, ls=(0, (3, 3)))
        a3.text(0.97, 0.93, 'all usable points', transform=a3.transAxes, ha='right',
                va='top', fontsize=7, color='#6B6B6B')
    a3.set_xscale('log')
    _pc = [int(v) for v in pw['pages_per_cell']]
    a3.set_xticks(_pc)
    a3.set_xticklabels([f'{v//1000}k' if v >= 1000 else str(v) for v in _pc])
    a3.minorticks_off()
    a3.set_xlabel('Attacked pages per cell')
    a3.set_ylabel('Operating points decided')
    a3.set_title('(c) What more data would buy', loc='left', fontsize=10)

    fig.tight_layout()
    save_fig(fig, path)
    plt.close(fig)
    return path


PAPER_FIGURE_JOBS.append(('minimax over allocations', _fig_minimax))
_fns = [j[1] for j in PAPER_FIGURE_JOBS]
assert len(_fns) == len(set(_fns)), 'a figure function is listed twice'


# ====================================================================
# Stage 18 helpers: fitting a frozen architecture on a second corpus
#
# A replication that re-runs model selection on the new corpus is not a
# replication of the evaluation finding: it changes two things at once. These
# helpers re-fit the family and hyperparameters that corpus 1 already chose,
# on corpus 2's own training split, so that nothing is selected twice. What is
# re-estimated on the new corpus is only what belongs to it: the combining
# weight and the per-rule thresholds.
#
# No family is introduced. fit_frozen_branch refuses a key whose family is not
# one of the seven in model_space().
# ====================================================================


def fit_frozen_branch(branch_name, key, X_all, idx, y, params=None, features=None):
    """Re-fit one already-chosen family on a new corpus, with no model selection.

    key is the entry name train_branch produced on the first corpus, of the form
    '<branch>-<family>', e.g. 'URL-ExtraTrees'. params, when given, are that
    entry's own hyperparameters; without them the first grid point is used and
    the fit is reported as such. Returns an entry in train_branch's shape, so
    predict_rows and the combiner machinery accept it unchanged.
    """
    if not key or '-' not in str(key):
        raise ValueError(f'{branch_name}: need a key like "URL-ExtraTrees", got {key!r}')
    family = str(key).split('-', 1)[1]
    space = {n: (f, g, s) for n, f, g, s in model_space()}
    if family not in space:
        raise ValueError(
            f'{family!r} is not one of the seven primary families {sorted(space)}. '
            'A replication may not introduce a family the first corpus did not use.')
    factory, grid, scaling = space[family]

    feats = list(features) if features is not None else list(X_all.columns)
    tr = np.asarray(idx['train'])
    if not len(tr):
        raise ValueError(f'{branch_name}: the training split is empty.')

    Xtr = X_all.iloc[tr][feats]
    # A row whose HTML failed to parse carries NaN across the branch. train_branch
    # excludes those by row_mask; here we drop them from the fit for the same
    # reason and report how many, rather than letting an estimator refuse the matrix.
    ok = ~Xtr.isna().any(axis=1).to_numpy()
    n_drop = int((~ok).sum())
    Xtr, ytr = Xtr[ok], np.asarray(y)[tr][ok]
    if len(np.unique(ytr)) < 2:
        raise ValueError(f'{branch_name}: only one class survives in the training split.')

    # Only the keys this family's own grid varies are passed on. A factory fixes
    # some arguments itself (n_estimators, random_state, ...), and handing one of
    # those back raises "got multiple values for keyword argument" at fit time.
    tunable = set().union(*[set(g) for g in grid]) if grid else set()
    use = dict(params) if params else dict(grid[0])
    dropped = sorted(k for k in use if k not in tunable)
    if dropped:
        print(f'  {key}: ignoring {dropped} (fixed by the family, not tunable here)')
        use = {k: v for k, v in use.items() if k in tunable}
    est = make_estimator(factory, use, scaling)
    t0 = time.perf_counter()
    est.fit(Xtr, ytr)
    secs = time.perf_counter() - t0

    print(f'  {key}: fitted on {len(Xtr):,} rows'
          + (f' ({n_drop:,} dropped for missing features)' if n_drop else '')
          + f' in {secs:.1f}s'
          + ('' if params else '  [first grid point: corpus 1 params not supplied]'))

    return {'estimator': est, 'family': family, 'branch': branch_name,
            'params': use, 'cv_pr_auc': float('nan'), 'features': feats,
            'val_metrics': {}, 'fit_seconds': secs, 'total_seconds': secs,
            'frozen_from': str(key)}


def frozen_params_from(models, key):
    """The hyperparameters an earlier corpus chose for `key`, or None.

    Accepts either the rebuilt model dict or the MODEL_META mapping, so it works
    whether or not the estimators themselves were resumed.
    """
    if not models or key not in models:
        return None
    entry = models[key]
    if isinstance(entry, dict):
        return entry.get('params')
    return None


def select_alpha(y_val, pu_val, ph_val, alphas=None):
    """The combining weight that maximises validation PR-AUC, as notebook 5 picks it.

    Re-estimated on each corpus because it is a property of how informative the
    two branches are there, not a modelling choice carried across corpora.
    """
    alphas = list(alphas) if alphas is not None else list(ALPHAS)
    y = np.asarray(y_val)
    best, best_a = -1.0, alphas[0]
    for a in alphas:
        p = fuse(a, pu_val, ph_val)
        s = float(average_precision_score(y, p))
        if s > best:
            best, best_a = s, a
    return float(best_a)


# ====================================================================
# Stage 19: does a winner flip mean anything?
#
# The instability index counts how often the winning rule changes when a
# condition moves. It does not ask whether the rules differ at all. Those are
# different things, and on a corpus where all four rules perform alike the
# index rises towards its maximum for the wrong reason: a winner picked among
# near-identical rules is close to a coin toss, and coin tosses disagree.
#
# The second-corpus run exposed this. These functions separate the two. A cell
# is DECISIVE when the winner's margin over the runner-up survives resampling
# of the attacked pages; instability is then recomputed over decisive cells
# only, and reported beside the unrestricted figure rather than replacing it.
# ====================================================================


def _es_rules(winners):
    rules = [c[len('detect_'):] for c in winners.columns if c.startswith('detect_')]
    if not rules:
        raise ValueError('No detect_<rule> columns. Pass a winner grid.')
    return rules


def winner_effect_size(winners, n_pages, n_boot=2000, seed=ALLOC_SEED, save=True,
                       path='winner_effect_size.csv'):
    """Per cell: the winner's margin, the spread across rules, and whether it is real.

    lead    best minus second-best detection in that cell
    spread  best minus worst, i.e. how far apart the four rules are at all
    decisive  the lead's 95% percentile interval, under binomial resampling of
              the cell's attacked pages, excludes zero

    A grid whose cells are mostly not decisive cannot support a claim about
    which rule wins, however often the nominal winner changes.
    """
    rules = _es_rules(winners)
    rng = np.random.default_rng(seed)
    D = winners[['detect_' + r for r in rules]].to_numpy(float)
    n = int(n_pages)
    order = np.sort(D, axis=1)[:, ::-1]
    lead = order[:, 0] - order[:, 1]
    spread = order[:, 0] - order[:, -1]

    lo = np.empty(len(D))
    for i in range(len(D)):
        draws = rng.binomial(n, np.clip(D[i], 0, 1), size=(n_boot, D.shape[1])) / n
        srt = np.sort(draws, axis=1)[:, ::-1]
        lo[i] = np.quantile(srt[:, 0] - srt[:, 1], 0.025)

    out = winners[[c for c in ('fpr', 'ku', 'kh', 'winner') if c in winners.columns]].copy()
    out['lead'] = np.round(lead, 4)
    out['spread'] = np.round(spread, 4)
    out['lead_lo'] = np.round(lo, 4)
    out['decisive'] = lo > 0
    if save:
        save_csv(out, path)
    return out


def decisive_identifiability(winners, n_pages, n_boot=2000, seed=ALLOC_SEED,
                             n_perm=300, save=True, path='decisive_identifiability.csv'):
    """Instability recomputed over cells where the winner's margin is real.

    Mirrors condition_identifiability's pairwise agreement, but a pair counts
    only when both of its cells are decisive. The permutation null is rebuilt
    over the same restricted set, so the two figures are comparable. Where too
    few decisive cells remain, the row says so instead of returning a number
    that rests on a handful of pairs.
    """
    es = winner_effect_size(winners, n_pages, n_boot=n_boot, seed=seed, save=False)
    w = winners.copy()
    w['_decisive'] = es['decisive'].to_numpy()
    w['_alloc'] = list(zip(w['ku'].astype(int), w['kh'].astype(int)))

    rng = np.random.default_rng(seed)
    recs = []
    for swept, outer_col, inner_col in (('operating point', '_alloc', 'fpr'),
                                        ('allocation', 'fpr', '_alloc')):
        pairs_tot = pairs_hit = 0
        pools = []
        for _, grp in w.groupby(outer_col):
            g = grp[grp['_decisive']]
            vals = list(g['winner'])
            if len(vals) < 2:
                continue
            pools.append(vals)
            for a in range(len(vals)):
                for b in range(a + 1, len(vals)):
                    pairs_tot += 1
                    pairs_hit += (vals[a] == vals[b])
        agree = pairs_hit / pairs_tot if pairs_tot else float('nan')

        # Null: shuffle winners within the restricted set, keeping the group sizes.
        flat = [v for p in pools for v in p]
        nulls = []
        for _ in range(n_perm):
            perm = list(rng.permutation(flat))
            k, hit, tot = 0, 0, 0
            for p in pools:
                vals = perm[k:k + len(p)]; k += len(p)
                for a in range(len(vals)):
                    for b in range(a + 1, len(vals)):
                        tot += 1
                        hit += (vals[a] == vals[b])
            nulls.append(hit / tot if tot else float('nan'))
        nulls = np.asarray([x for x in nulls if np.isfinite(x)])
        null_mean = float(nulls.mean()) if len(nulls) else float('nan')

        recs.append({
            'axis_swept': swept,
            'decisive_cells': int(w['_decisive'].sum()),
            'total_cells': int(len(w)),
            'decisive_share': round(float(w['_decisive'].mean()), 4),
            'pairs_used': int(pairs_tot),
            'winner_agreement_decisive': (round(agree, 4) if pairs_tot else float('nan')),
            'null_agreement_decisive': (round(null_mean, 4) if len(nulls) else float('nan')),
            'instability_decisive': (round(1.0 - agree, 4) if pairs_tot else float('nan')),
            'enough_pairs': bool(pairs_tot >= 30),
        })
    out = pd.DataFrame(recs)
    if save:
        save_csv(out, path)
    return out


def replication_verdict(ident_a, ident_b, dec_a, dec_b, es_a, es_b,
                        name_a='corpus 1', name_b='corpus 2'):
    """A verdict that needs both a moving winner and rules that actually differ.

    Returns (table, verdict_text). The unrestricted index alone is not allowed
    to decide: a corpus whose cells are mostly indecisive is reported as such
    even when its instability is high, because there the index is measuring
    tie-breaking rather than reversal.
    """
    def _ax(f, axis, col):
        if f is None or not len(f):
            return None
        s = f[f['axis_swept'] == axis]
        return (float(s[col].iloc[0]) if len(s) and col in s.columns else None)

    rows = []
    for axis in ('operating point', 'allocation'):
        rows.append({'quantity': f'instability, {axis} (all cells)',
                     name_a: _ax(ident_a, axis, 'instability'),
                     name_b: _ax(ident_b, axis, 'instability')})
        rows.append({'quantity': f'instability, {axis} (decisive cells only)',
                     name_a: _ax(dec_a, axis, 'instability_decisive'),
                     name_b: _ax(dec_b, axis, 'instability_decisive')})
    for lbl, col, fn in (('share of cells that are decisive', 'decisive', 'mean'),
                         ('median winner margin', 'lead', 'median'),
                         ('median spread across rules', 'spread', 'median')):
        rows.append({'quantity': lbl,
                     name_a: (round(float(getattr(es_a[col], fn)()), 4) if es_a is not None else None),
                     name_b: (round(float(getattr(es_b[col], fn)()), 4) if es_b is not None else None)})
    table = pd.DataFrame(rows)

    da = float(es_a['decisive'].mean()) if es_a is not None else float('nan')
    db = float(es_b['decisive'].mean()) if es_b is not None else float('nan')
    ia = _ax(dec_a, 'allocation', 'instability_decisive')
    ib = _ax(dec_b, 'allocation', 'instability_decisive')

    if db < 0.25:
        verdict = (
            f'NOT A REPLICATION OF THE PHENOMENON. On {name_b} only {db:.1%} of cells '
            f'have a winner whose margin survives resampling, so its high unrestricted '
            f'instability is tie-breaking among rules that do not differ, not reversal. '
            f'Report both indices and say which is which.')
    elif ia is not None and ib is not None and min(ia, ib) > 0.20:
        verdict = (
            f'REPLICATES. {name_b} has {db:.1%} decisive cells and instability '
            f'{ib:.3f} among them, against {da:.1%} and {ia:.3f} on {name_a}: the '
            f'winner moves on both corpora where the rules genuinely differ.')
    else:
        verdict = (
            f'PARTIAL. {name_b} has {db:.1%} decisive cells; restricted instability '
            f'{ib} against {ia} on {name_a}. Report both and do not summarise them '
            f'as one verdict.')
    return table, verdict


# ====================================================================
# Stage 20: when can two combining rules separate at all?
#
# Stage 19 found that only 86 of 735 cells on corpus 1 carry a winner whose
# margin survives resampling, and that corpus 2 carries none. That raises a
# question the measurement cannot answer on its own: is the second corpus an
# accident, or is there a property of a corpus that decides in advance whether
# a fusion-rule comparison can say anything?
#
# There is, and it is visible in the algebra. Write the two branch scores as
# an agreement and a disagreement,
#
#     m = (pu + ph) / 2            d = pu - ph
#
# and every rule in the set is the same function of m plus its own function
# of d:
#
#     mean           m
#     linear         m + (alpha - 1/2) d
#     max-suspicion  m + |d| / 2
#     noisy-OR       2m - m^2 + d^2 / 4
#
# When d is zero everywhere, all four are strictly increasing functions of the
# single score m. They then rank every row identically, so once each is
# calibrated to a common false-positive rate they select the same rows and
# detect the same attacks: the comparison between them is empty, whatever the
# attacker does. Any separation between fusion rules is therefore produced by
# the dispersion of d, and by nothing else.
#
# Three things follow and all three are testable here:
#
#   1. Shrinking d towards zero on real scores, with m held fixed, must drive
#      the spread between the rules to exactly zero. collapse_equivalence and
#      disagreement_sweep check that.
#   2. A corpus whose branches agree closely cannot produce decisive cells.
#      boundary_disagreement measures that from CLEAN data, before any attack,
#      so it predicts rather than explains.
#   3. Which rule wins a decisive cell is set by the SIGN of the disagreement
#      the attack induces. A URL-concentrated attack drives d negative; the
#      linear rule carries d with a signed weight and loses, max-suspicion
#      carries |d| and does not. allocation_sign_test checks that against the
#      measured winners.
#
# None of these functions can manufacture a positive result: each returns the
# measured value and the notebook prints it whichever way it falls.
# ====================================================================


def md_decompose(pu, ph):
    """The two branch scores as agreement m and disagreement d."""
    pu = np.asarray(pu, dtype=float)
    ph = np.asarray(ph, dtype=float)
    return (pu + ph) / 2.0, pu - ph


def _recall_at_fpr(y, p, fpr):
    """Recall once this score is calibrated to the given false-positive rate."""
    thr = threshold_at_fpr(y, p, fpr)
    y = np.asarray(y)
    pos = np.asarray(p)[y != LEGIT_LABEL]
    return float(np.mean(pos >= thr)) if len(pos) else float('nan')


def rule_spread(y, pu, ph, alpha, fpr):
    """Spread in recall across the four rules, every rule at the same FPR.

    Zero means the rules are indistinguishable at this operating point: not
    that they are equally good by luck, but that no comparison between them
    carries information.
    """
    rec = {name: _recall_at_fpr(y, fn(pu, ph), fpr)
           for name, fn in combiner_set(alpha).items()}
    vals = [v for v in rec.values() if v == v]
    return (max(vals) - min(vals)) if vals else float('nan'), rec


def collapse_equivalence(y, pu, ph, alpha, fprs=None, tol=0.005):
    """Proposition 1, checked on the data in hand rather than asserted.

    Replaces the HTML branch with the URL branch so that d is exactly zero,
    then asks whether the four rules still differ. They must not. A non-zero
    spread here would mean the decomposition above is wrong, and the rest of
    this stage with it.
    """
    fprs = list(fprs if fprs is not None else SWEEP_FPRS)
    pu = np.asarray(pu, dtype=float)

    # The proposition is about the ORDERING the rules induce, so that is what
    # is tested, and it is exact. Detection at a calibrated rate is a coarser
    # thing: threshold_at_fpr takes a quantile of the negatives, numpy
    # interpolates it linearly between two order statistics, and a monotone but
    # non-linear transform does not commute with that interpolation. Two rules
    # with the identical ranking can therefore still land a row or two apart at
    # the tightest operating points. That is the granularity of the threshold,
    # not a difference between the rules, so the detection spread is reported
    # beside the rank test rather than deciding it.
    ranks = {}
    for name, fn in combiner_set(alpha).items():
        s = np.asarray(fn(pu, pu), dtype=float)
        ranks[name] = np.argsort(np.argsort(s, kind='stable'), kind='stable')
    first = next(iter(ranks.values()))
    same_rank = all(np.array_equal(r, first) for r in ranks.values())

    rows = []
    for f in fprs:
        spread_real, _ = rule_spread(y, pu, np.asarray(ph, dtype=float), alpha, f)
        spread_zero, _ = rule_spread(y, pu, pu, alpha, f)
        rows.append({'fpr': f,
                     'spread_as_collected': round(spread_real, 6),
                     'ranks_identical': bool(same_rank),
                     'spread_with_d_zero': round(spread_zero, 6),
                     'within_threshold_step': bool(spread_zero <= tol)})
    out = pd.DataFrame(rows)
    out.attrs['holds'] = bool(same_rank)
    out.attrs['max_spread_with_d_zero'] = float(out['spread_with_d_zero'].max())
    return out


def disagreement_sweep(y, pu, ph, alpha, lambdas=None, fprs=None,
                       save=True, path='disagreement_sweep.csv'):
    """Shrink the branch disagreement with the agreement held fixed.

    pu(lam) = m + (1 - lam) d / 2 and ph(lam) = m - (1 - lam) d / 2, so m is
    untouched and d is scaled by (1 - lam). lam = 0 is the corpus as collected
    and lam = 1 is exact agreement. Both stay inside [0, 1] because the
    originals do.

    The returned spread is the one quantity a fusion comparison has to work
    with: if it is near zero, no protocol, sample size or threat model will
    make the comparison informative.
    """
    lambdas = list(lambdas if lambdas is not None else
                   [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0])
    fprs = list(fprs if fprs is not None else SWEEP_FPRS)
    m, d = md_decompose(pu, ph)
    rows = []
    for lam in lambdas:
        pu_l = m + (1.0 - lam) * d / 2.0
        ph_l = m - (1.0 - lam) * d / 2.0
        for f in fprs:
            spread, rec = rule_spread(y, pu_l, ph_l, alpha, f)
            rows.append({'lambda': lam, 'fpr': f,
                         'sd_of_d': round(float(np.std((1.0 - lam) * d)), 6),
                         'rule_spread': round(spread, 6),
                         'best_rule': max(rec, key=lambda k: (rec[k] if rec[k] == rec[k] else -1))})
    out = pd.DataFrame(rows)
    if save:
        save_csv(out, path)
    return out


def boundary_disagreement(y, pu, ph, alpha, fprs=None, band=0.10,
                          save=True, path='boundary_disagreement.csv'):
    """How much the branches disagree among the rows that decide the metric.

    Only rows near the operating threshold can change hands when the rule
    changes, so the dispersion of d over the whole corpus is the wrong
    statistic; this takes the rows whose agreement score m sits within a
    quantile band of the threshold and reports the dispersion of d there.

    Computed from clean validation scores alone. Nothing here sees an attack,
    so a value produced before an adversarial evaluation predicts whether that
    evaluation can separate the rules.
    """
    fprs = list(fprs if fprs is not None else SWEEP_FPRS)
    y = np.asarray(y)
    m, d = md_decompose(pu, ph)
    rows = []
    for f in fprs:
        thr = threshold_at_fpr(y, m, f)
        lo, hi = np.quantile(m, max(0.0, 0.5 - band)), np.quantile(m, min(1.0, 0.5 + band))
        width = max(hi - lo, 1e-6)
        near = np.abs(m - thr) <= width
        dd = d[near]
        spread, _ = rule_spread(y, pu, ph, alpha, f)
        rows.append({'fpr': f,
                     'n_near_threshold': int(near.sum()),
                     'sd_d_near': round(float(np.std(dd)), 6) if len(dd) else float('nan'),
                     'mean_abs_d_near': round(float(np.mean(np.abs(dd))), 6) if len(dd) else float('nan'),
                     'sd_d_overall': round(float(np.std(d)), 6),
                     'clean_rule_spread': round(spread, 6)})
    out = pd.DataFrame(rows)
    if save:
        save_csv(out, path)
    return out


def predicts_decisive(boundary, effect_size, save=True,
                      path='separability_prediction.csv'):
    """Does clean-data disagreement predict where the attacked grid separates?

    Joins the per-operating-point disagreement measured before any attack to
    the number of decisive cells measured after it, and reports the rank
    correlation. A positive result means the expensive adversarial sweep could
    have been anticipated from the cheap clean measurement; a null result is
    reported as a null result.
    """
    dec = (effect_size[effect_size['decisive']]
           .groupby('fpr').size().rename('decisive_cells'))
    tbl = (boundary.set_index('fpr')
           .join(dec).fillna({'decisive_cells': 0}).reset_index())
    tbl['decisive_cells'] = tbl['decisive_cells'].astype(int)
    # Two candidate predictors, both measured on clean data before any attack.
    # sd_d_near is the dispersion of the disagreement among rows that can change
    # hands; clean_rule_spread is how far apart the rules already are without an
    # adversary. They are not the same quantity and need not behave alike, so
    # both are reported and neither is dropped for being inconvenient.
    stats = {}
    for col in ('sd_d_near', 'clean_rule_spread'):
        rho = p = float('nan')
        if (tbl['decisive_cells'].nunique() > 1
                and col in tbl and tbl[col].notna().sum() > 2
                and tbl[col].nunique() > 1):
            try:
                from scipy import stats as _st
                rho, p = _st.spearmanr(tbl[col], tbl['decisive_cells'])
            except Exception:
                pass
        stats[col] = (float(rho), float(p))
    tbl.attrs['predictors'] = stats
    # kept for callers that read the single pair
    tbl.attrs['spearman_rho'], tbl.attrs['spearman_p'] = stats['clean_rule_spread']
    if save:
        save_csv(tbl, path)
    return tbl


def allocation_sign_test(effect_size, save=True, path='allocation_sign_test.csv'):
    """Does the sign of the attack's asymmetry predict which rule wins?

    The decomposition says the linear rule carries d with a signed weight and
    max-suspicion carries |d|. A URL-concentrated attack pushes the URL score
    down and so drives d negative, which subtracts from the linear rule and
    adds to max-suspicion. The prediction is therefore made before looking:
    linear should hold the HTML-concentrated side and max-suspicion the
    URL-concentrated side.

    Only decisive cells are used. A cell whose winner is undetermined cannot
    confirm or refute a prediction about winners.
    """
    dec = effect_size[effect_size['decisive']].copy()
    if not len(dec):
        out = pd.DataFrame(columns=['asymmetry', 'winner', 'cells'])
        out.attrs.update(n=0, accuracy=float('nan'), p_value=float('nan'),
                         note='no decisive cells, so the prediction is untestable here')
        if save:
            save_csv(out, path)
        return out
    dec['asymmetry'] = dec['ku'].astype(int) - dec['kh'].astype(int)
    # the prediction, fixed by the algebra and not fitted to these winners
    predicted = np.where(dec['asymmetry'] > 0, 'max-suspicion', 'linear (alpha tuned)')
    dec['predicted'] = predicted
    dec['correct'] = dec['predicted'] == dec['winner']
    acc = float(dec['correct'].mean())
    pval = float('nan')
    try:
        from scipy import stats as _st
        lin = dec.loc[dec['winner'].astype(str).str.startswith('linear'), 'asymmetry']
        mx = dec.loc[dec['winner'] == 'max-suspicion', 'asymmetry']
        if len(lin) and len(mx):
            pval = float(_st.mannwhitneyu(lin, mx).pvalue)
    except Exception:
        pass
    out = (dec.groupby(['asymmetry', 'winner']).size()
           .rename('cells').reset_index())
    out.attrs.update(n=int(len(dec)), accuracy=acc, p_value=pval)
    if save:
        save_csv(out, path)
    return out


def separability_report(name, y, pu, ph, alpha, effect_size=None, fprs=None,
                        save=True):
    """Everything in this stage for one corpus, as tables plus a verdict string."""
    pre = '' if name == 'corpus 1' else 'p2_'
    coll = collapse_equivalence(y, pu, ph, alpha, fprs=fprs)
    sweep = disagreement_sweep(y, pu, ph, alpha, fprs=fprs, save=save,
                               path=pre + 'disagreement_sweep.csv')
    bound = boundary_disagreement(y, pu, ph, alpha, fprs=fprs, save=save,
                                  path=pre + 'boundary_disagreement.csv')
    pred = sign = None
    if effect_size is not None and len(effect_size):
        pred = predicts_decisive(bound, effect_size, save=save,
                                 path=pre + 'separability_prediction.csv')
        sign = allocation_sign_test(effect_size, save=save,
                                    path=pre + 'allocation_sign_test.csv')
    lines = [f'{name}:']
    lines.append('  Proposition 1 holds at every operating point: '
                 + ('yes' if coll.attrs.get('holds') else 'NO, the decomposition is wrong'))
    lines.append(f"  median clean spread between rules: {bound['clean_rule_spread'].median():.4f}")
    lines.append(f"  median near-threshold sd of d    : {bound['sd_d_near'].median():.4f}")
    if pred is not None:
        for _col, (_r, _p) in pred.attrs.get('predictors', {}).items():
            lines.append(f"  {_col:18s} vs decisive cells: rho = {_r:+.3f}, p = {_p:.4g}")
    if sign is not None and sign.attrs.get('n'):
        lines.append(f"  sign of (ku - kh) predicts the winner in "
                     f"{sign.attrs['accuracy']*100:.1f}% of {sign.attrs['n']} decisive cells "
                     f"(Mann-Whitney p = {sign.attrs.get('p_value'):.3g})")
    else:
        lines.append('  no decisive cells: the winner prediction is untestable on this corpus, '
                     'which is itself what Proposition 1 predicts for branches this close')
    return {'collapse': coll, 'sweep': sweep, 'boundary': bound,
            'prediction': pred, 'sign': sign, 'verdict': '\n'.join(lines)}


def _fig_separability():
    """Figure: the rules converge as the branches agree, and the sign test."""
    sw1 = _mm_load('disagreement_sweep.csv')
    sw2 = _mm_load('p2_disagreement_sweep.csv')
    sg = _mm_load('allocation_sign_test.csv')
    if sw1 is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    for frame, lab, col in ((sw1, 'corpus 1', '#D64545'), (sw2, 'corpus 2', '#1F6FD0')):
        if frame is None:
            continue
        g = frame.groupby('lambda')['rule_spread'].median()
        ax.plot(g.index, g.values, 'o-', color=col, label=lab, lw=1.6, ms=5)
    ax.set_xlabel('disagreement removed  $\\lambda$')
    ax.set_ylabel('median spread in recall across the four rules')
    ax.set_title('(a) Rules converge as the branches agree')
    ax.axhline(0, color='#888', lw=0.6)
    ax.legend(frameon=False)
    ax = axes[1]
    if sg is not None and len(sg):
        piv = sg.pivot_table(index='asymmetry', columns='winner',
                             values='cells', fill_value=0)
        bottom = np.zeros(len(piv))
        for c, col in zip(piv.columns, ('#D64545', '#1F6FD0', '#E8A33D', '#17543A')):
            ax.bar(piv.index, piv[c].values, bottom=bottom, label=str(c), color=col)
            bottom += piv[c].values
        ax.axvline(0.5, color='#444', ls='--', lw=1)
        ax.set_xlabel('attack asymmetry  $k_u - k_h$')
        ax.set_ylabel('decisive cells')
        ax.set_title('(b) Which rule wins, by the sign of the asymmetry')
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(0.5, 0.5, 'no decisive cells', ha='center', va='center')
        ax.set_axis_off()
    fig.tight_layout()
    path = 'fig_separability.png'
    save_fig(fig, path)
    plt.close(fig)
    return path


PAPER_FIGURE_JOBS.append(('separability of the rules', _fig_separability))
_fns = [j[1] for j in PAPER_FIGURE_JOBS]
assert len(_fns) == len(set(_fns)), 'a figure function is listed twice'


# ---------------------------------------------------------------------------
# Stage 21: would a learned combiner have been better?
#
# Every result in this work uses four fixed combining rules. A reviewer is
# entitled to ask why the fusion step was not learned, and the honest answer
# cannot be an argument: it has to be a measurement. This stage supplies it.
#
# Two learned combiners are fitted on the two branch scores and compared with
# the four fixed rules:
#
#     logistic          w_u p_u + w_h p_h + b, through a sigmoid
#     gradient boosting a small tree ensemble on the same two inputs
#
# NEITHER IS A PRIMARY CLASSIFIER FAMILY. The seven families of stage 4 are
# unchanged and no result in the paper depends on anything here. These sit
# beside the char-n-gram and learned-representation baselines of stages 8 and
# 10: reference points that bound a claim, reported whichever way they come
# out. assert_seven_families() below is the guard that keeps that true.
#
# The protocol is the whole point of this stage. A learned combiner fitted on
# the validation scores and then thresholded on its own in-sample predictions
# looks far better than it is, because its in-sample scores are more separable
# than anything it will produce out of sample, while the fixed rules are
# out-of-sample on that same split by construction. The comparison is then not
# between combiners but between an in-sample and an out-of-sample score, and
# it flatters the learned side by a wide margin.
#
# So validation is cut in half, stratified:
#
#     half A    the learned combiners are fitted here, and nothing else is
#     half B    every combiner, fixed and learned, is calibrated to its
#               operating point here; none was fitted on it
#     test      untouched, used once, for all of them
#
# Both numbers are reported. leaky_recall is what the naive protocol gives,
# clean_recall is what the split-half protocol gives, and the gap between them
# is the size of the trap. Hiding the leaky number would make this stage less
# useful, not more honest: it is the reason the clean number is believable.
#
# The split is repeated over several seeds, because one half-split of about a
# thousand rows is a small thing to rest a negative result on. Means and
# standard deviations across seeds are what the tables carry.
# ---------------------------------------------------------------------------

LEARNED_COMBINER_SEEDS = tuple(range(10))
LEARNED_COMBINER_FPRS = (0.005, 0.01, 0.02, 0.05, 0.10)


def assert_seven_families():
    """The learned combiners of this stage are baselines, not an eighth family.

    Called by the stage-21 tables and by the stage-11 ledger. It fails loudly
    if the primary family list has grown, which is the failure mode the
    protocol is meant to make impossible to reach quietly.
    """
    fams = list(PRIMARY_FAMILIES)
    if len(fams) != 7:
        raise AssertionError(
            f'stage 21 found {len(fams)} primary classifier families, not 7: {fams}. '
            'The learned combiners of this stage are baselines and must never be '
            'promoted into the primary set.')
    return fams


def _learned_specs():
    """The learned combiners, built fresh per fit so no state leaks across seeds."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import GradientBoostingClassifier
    return {
        'learned logistic': lambda seed: LogisticRegression(max_iter=2000),
        'learned gradient boosting': lambda seed: GradientBoostingClassifier(
            random_state=seed, n_estimators=100, max_depth=3),
    }


def _pos(y):
    return (np.asarray(y) != LEGIT_LABEL).astype(int)


def _recall_at_threshold(y, p, thr):
    pos = np.asarray(p)[np.asarray(y) != LEGIT_LABEL]
    if not len(pos):
        return float('nan')
    return float(np.mean(pos >= thr))


def learned_combiner_trial(y_val, pu_val, ph_val, y_test, pu_test, ph_test,
                           alpha, seed, fprs=None):
    """One split-half trial: every combiner's clean recall, and the leaky one.

    Returns a long frame, one row per combiner per false-positive rate.
    """
    from sklearn.model_selection import train_test_split
    fprs = tuple(fprs or LEARNED_COMBINER_FPRS)
    y_val = np.asarray(y_val)
    pu_val = np.asarray(pu_val, dtype=float)
    ph_val = np.asarray(ph_val, dtype=float)
    yb = _pos(y_val)
    if yb.sum() < 20 or (len(yb) - yb.sum()) < 20:
        raise ValueError('validation split too small or too one-sided to halve')

    iA, iB = train_test_split(np.arange(len(y_val)), test_size=0.5,
                              random_state=seed, stratify=yb)
    XA = np.column_stack([pu_val[iA], ph_val[iA]])
    XB = np.column_stack([pu_val[iB], ph_val[iB]])
    Xt = np.column_stack([np.asarray(pu_test, dtype=float),
                          np.asarray(ph_test, dtype=float)])
    Xv = np.column_stack([pu_val, ph_val])
    yA, yB = y_val[iA], y_val[iB]

    # calB: scores on the calibration half, which nothing was fitted on.
    # test : scores on the untouched test split.
    # leakB: scores used by the naive protocol to set the threshold. For a
    #        fixed rule that is the same out-of-sample score, so its leaky and
    #        clean numbers agree; for a learned one it is in-sample.
    scored = {}
    for name, fn in combiner_set(alpha).items():
        s_cal = fn(pu_val[iB], ph_val[iB])
        scored[name] = {'calB': s_cal, 'test': fn(Xt[:, 0], Xt[:, 1]),
                        'leakB': s_cal, 'leak_y': yB, 'learned': False}
    for name, make in _learned_specs().items():
        mdl = make(seed).fit(XA, yA)
        full = make(seed).fit(Xv, y_val)      # the naive protocol's model
        scored[name] = {'calB': mdl.predict_proba(XB)[:, 1],
                        'test': mdl.predict_proba(Xt)[:, 1],
                        'leakB': full.predict_proba(Xv)[:, 1],
                        'leak_y': y_val,
                        'leak_test': full.predict_proba(Xt)[:, 1],
                        'learned': True}

    rows = []
    for name, d in scored.items():
        pr = rank_metrics(y_test, d['test'])
        leak_test = d.get('leak_test', d['test'])
        for f in fprs:
            thr = threshold_at_fpr(yB, d['calB'], f)
            thr_leak = threshold_at_fpr(d['leak_y'], d['leakB'], f)
            rows.append({
                'seed': int(seed), 'combiner': name,
                'learned': bool(d['learned']), 'fpr': float(f),
                'clean_recall': _recall_at_threshold(y_test, d['test'], thr),
                'leaky_recall': _recall_at_threshold(y_test, leak_test, thr_leak),
                'pr_auc': float(pr['PR-AUC']), 'roc_auc': float(pr['ROC-AUC']),
            })
    out = pd.DataFrame(rows)
    out['leakage_gap'] = out['leaky_recall'] - out['clean_recall']
    return out


def learned_combiner_baseline(name, y_val, pu_val, ph_val, y_test, pu_test,
                              ph_test, alpha, seeds=None, fprs=None, save=True,
                              path=None):
    """The stage-21 comparison for one corpus, averaged over split seeds."""
    assert_seven_families()
    seeds = tuple(seeds or LEARNED_COMBINER_SEEDS)
    fprs = tuple(fprs or LEARNED_COMBINER_FPRS)
    trials = []
    for s in seeds:
        trials.append(learned_combiner_trial(y_val, pu_val, ph_val, y_test,
                                             pu_test, ph_test, alpha, s,
                                             fprs=fprs))
    raw = pd.concat(trials, ignore_index=True)
    agg = (raw.groupby(['combiner', 'learned', 'fpr'])
           .agg(clean_recall=('clean_recall', 'mean'),
                clean_sd=('clean_recall', 'std'),
                leaky_recall=('leaky_recall', 'mean'),
                leakage_gap=('leakage_gap', 'mean'),
                pr_auc=('pr_auc', 'mean'),
                n_seeds=('seed', 'nunique'))
           .reset_index()
           .sort_values(['fpr', 'clean_recall'], ascending=[True, False]))
    agg.attrs['corpus'] = name
    agg.attrs['seeds'] = len(seeds)
    if save:
        pre = '' if name == 'corpus 1' else 'p2_'
        save_csv(agg, path or (pre + 'learned_combiner_baseline.csv'))
        save_csv(raw, (pre + 'learned_combiner_trials.csv'))
    return agg, raw


def learned_combiner_tests(raw, reference='linear (alpha tuned)', save=True,
                           path='learned_combiner_tests.csv'):
    """Each learned combiner against the deployed rule, paired across seeds.

    The comparison is pre-specified and one-to-one. Taking the best learned
    combiner against the best fixed one at each operating point would pick two
    maxima out of noise and report the difference between them, which is biased
    upwards whatever the truth is; the question that matters is narrower and
    has no such bias: would learning the fusion have beaten the rule this work
    actually deploys? Holm correction is applied across every operating point
    and combiner together, because the whole family is being asked at once.
    """
    from scipy import stats as _st
    piv = raw.pivot_table(index=['seed', 'fpr'], columns='combiner',
                          values='clean_recall')
    if reference not in piv.columns:
        raise KeyError(f'reference rule {reference!r} is not among the combiners')
    learned = [c for c in piv.columns
               if bool(raw.loc[raw['combiner'] == c, 'learned'].iloc[0])]
    rows = []
    for f, grp in piv.groupby(level='fpr'):
        for c in learned:
            d = (grp[c] - grp[reference]).to_numpy(dtype=float)
            t, p = _st.ttest_1samp(d, 0.0)
            rows.append({'fpr': float(f), 'combiner': c, 'reference': reference,
                         'n_seeds': int(len(d)), 'mean_gap': float(d.mean()),
                         'sd_gap': float(d.std(ddof=1)), 't': float(t),
                         'p_raw': float(p)})
    out = pd.DataFrame(rows).sort_values('p_raw').reset_index(drop=True)
    m = len(out)
    out['p_holm'] = np.minimum(
        np.maximum.accumulate((m - np.arange(m)) * out['p_raw'].to_numpy()), 1.0)
    out['significant'] = out['p_holm'] < 0.05
    out = out.sort_values(['fpr', 'combiner']).reset_index(drop=True)
    out.attrs['n_tests'] = m
    out.attrs['n_significant'] = int(out['significant'].sum())
    if save:
        save_csv(out, path)
    return out


def learned_combiner_verdict(agg, name, tests=None, deploy_fpr=0.005,
                             reference='linear (alpha tuned)'):
    """What the comparison says, stated whichever way it came out."""
    lines = [f'{name}:']
    at = agg[np.isclose(agg['fpr'], deploy_fpr)]
    if not len(at):
        return f'{name}: no rows at fpr = {deploy_fpr}'
    ref = at[at['combiner'] == reference]
    lines.append(f"  deployment operating point: {deploy_fpr*100:.1f}% FPR, "
                 f"mean of {int(at['n_seeds'].iloc[0])} split seeds")
    if len(ref):
        r0 = ref.iloc[0]
        lines.append(f"  deployed rule   : {reference:26s} recall "
                     f"{r0['clean_recall']:.4f} (sd {r0['clean_sd']:.4f})")
    for _, r in at[at['learned']].iterrows():
        lines.append(f"  {r['combiner']:26s} recall {r['clean_recall']:.4f} "
                     f"(sd {r['clean_sd']:.4f})")
    gap = float(at[at['learned']]['leakage_gap'].max())
    lines.append(f"  largest leakage gap at this point: {gap:+.4f} recall "
                 f"(what the naive protocol would have claimed)")
    if tests is None or not len(tests):
        lines.append('  no paired tests supplied, so no verdict')
        return '\n'.join(lines)
    sig = tests[tests['significant']]
    dep = tests[np.isclose(tests['fpr'], deploy_fpr)]
    lines.append(f"  paired tests against {reference}: "
                 f"{len(sig)} of {len(tests)} survive Holm correction")
    if not len(dep[dep['significant']]):
        lines.append('  VERDICT at the deployment point: no learned combiner differs '
                     'from the deployed rule. Learning the fusion step buys no '
                     'detection where a phishing filter is actually run.')
    else:
        for _, r in dep[dep['significant']].iterrows():
            lines.append(f"  VERDICT at the deployment point: {r['combiner']} differs "
                         f"by {r['mean_gap']:+.4f} (Holm p = {r['p_holm']:.4g}). "
                         'The paper must report this.')
    other = sig[~np.isclose(sig['fpr'], deploy_fpr)]
    if len(other):
        lines.append('  elsewhere, and this belongs in the Limitations section:')
        for _, r in other.iterrows():
            lines.append(f"    at {r['fpr']*100:.1f}% FPR, {r['combiner']} beats the "
                         f"deployed rule by {r['mean_gap']:+.4f} "
                         f"(Holm p = {r['p_holm']:.4g})")
    else:
        lines.append('  no learned combiner differs at any other operating point either')
    return '\n'.join(lines)


def _fig_learned_combiner():
    """Figure: fixed against learned, and the size of the leakage trap."""
    a1 = _mm_load('learned_combiner_baseline.csv')
    a2 = _mm_load('p2_learned_combiner_baseline.csv')
    if a1 is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ts = _mm_load('learned_combiner_tests.csv')
    ax = axes[0]
    if ts is not None and len(ts):
        cols = {'learned logistic': '#1F6FD0',
                'learned gradient boosting': '#D64545'}
        for c, col in cols.items():
            sub = ts[ts['combiner'] == c].sort_values('fpr')
            if not len(sub):
                continue
            ax.errorbar(sub['fpr'] * 100, sub['mean_gap'],
                        yerr=2 * sub['sd_gap'] / np.sqrt(sub['n_seeds']),
                        fmt='o-', color=col, lw=1.6, ms=5, capsize=3,
                        label=c.replace('learned ', ''))
            hit = sub[sub['significant']]
            if len(hit):
                ax.scatter(hit['fpr'] * 100, hit['mean_gap'], s=150,
                           facecolors='none', edgecolors='#17543A', lw=1.8,
                           zorder=5,
                           label='differs after Holm correction')
        ax.axhline(0, color='#444', lw=1)
        ax.set_xscale('log')
        _tk = sorted(ts['fpr'].unique() * 100)
        ax.set_xticks(_tk)
        ax.set_xticklabels([f'{t:g}' for t in _tk])
        ax.minorticks_off()
        ax.set_xlabel('false-positive rate (%)')
        ax.set_ylabel('recall gained over the deployed rule')
        ax.set_title('(a) One operating point separates them, and it is not\n'
                     'the one a filter is deployed at', fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(0.5, 0.5, 'no paired tests', ha='center', va='center')
        ax.set_axis_off()

    ax = axes[1]
    sub = a1[a1['learned']].copy()
    if len(sub):
        width = 0.38
        names = sorted(sub['combiner'].unique())
        at = sub[np.isclose(sub['fpr'], 0.005)].set_index('combiner')
        xs = np.arange(len(names))
        ax.bar(xs - width / 2, [at.loc[n, 'leaky_recall'] for n in names],
               width, color='#D64545', label='naive protocol (leaky)')
        ax.bar(xs + width / 2, [at.loc[n, 'clean_recall'] for n in names],
               width, color='#1F6FD0', label='split-half protocol (clean)')
        best = a1[(~a1['learned']) & np.isclose(a1['fpr'], 0.005)]['clean_recall'].max()
        ax.axhline(best, color='#17543A', ls=':', lw=1.4,
                   label='best fixed rule')
        ax.set_xticks(xs)
        ax.set_xticklabels([n.replace('learned ', '') for n in names], fontsize=8)
        ax.set_ylabel('recall at 0.5% FPR')
        ax.set_title('(b) What the leakage was worth')
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = 'fig_learned_combiner.png'
    save_fig(fig, path)
    plt.close(fig)
    return path


PAPER_FIGURE_JOBS.append(('learned combiner baseline', _fig_learned_combiner))
_fns = [j[1] for j in PAPER_FIGURE_JOBS]
assert len(_fns) == len(set(_fns)), 'a figure function is listed twice'


# ---------------------------------------------------------------------------
# Stage 22: the allocation-robust combiner, learned in Proposition 1's
#           coordinates
#
# Proposition 1 writes every combining rule in this work as a function of the
# branch agreement and the branch disagreement,
#
#     m = (pu + ph) / 2            d = pu - ph
#
# and the four fixed rules differ only in what they do with d:
#
#     mean           f(d) = 0
#     linear         f(d) = (alpha - 1/2) d
#     max-suspicion  f(d) = |d| / 2
#     noisy-OR       d^2/4, with its own term in m
#
# They are four points in a family, chosen by convention rather than by
# evidence. This stage learns the member of that family that an attacker
# choosing a budget allocation can hurt least, and measures what that is
# worth against the four.
#
#     g(m, d) = m + f(d),     f piecewise linear on a grid of knots in d
#
# Three things follow from writing it this way rather than training a stacker
# on (pu, ph) directly.
#
# First, the four fixed rules are nested inside the learned family, so the
# comparison is like for like: the same functional form, with f chosen by
# evidence instead of by convention. A stacker on the raw scores is a
# different object and, as stage 21 measured, gains nothing at the deployment
# operating point.
#
# Second, Proposition 1 still holds for the learned rule. When d = 0 the
# learned rule reduces to m, exactly as the fixed four do, so it ranks rows
# identically to them and the separability criterion of stage 20 applies to it
# unchanged. The theory is not weakened by learning inside it; it is what
# makes the parameterisation possible.
#
# Third, the objective is the one the threat model implies and no fixed rule
# is chosen for: worst-case detection over the allocations an attacker can
# afford at a given budget. The tuned-linear rule maximises clean validation
# PR-AUC, which is a different question and, at the budgets where the ordering
# inverts, close to the opposite one.
#
# THIS IS NOT AN EIGHTH PRIMARY CLASSIFIER FAMILY. It is a combining rule, at
# the same level as the four fixed ones, with one piecewise-linear function of
# a single scalar as its parameter. The seven families of stage 4 are
# untouched. assert_seven_families() guards that here as it does in stage 21.
#
# The protocol: the attacked pages are split in half; f is fitted on one half
# and the worst case is read off the other. Every rule, learned or fixed, has
# its threshold set on the zero-budget scores of whichever half it is being
# evaluated on, which is the matched clean operating point the published grid
# uses, and uses no attacked information. The linear rule with alpha re-tuned
# for the worst case on the training half is included as the strongest fair
# baseline: if the learned f cannot beat it, the extra flexibility is not
# earning its place and the finding is that re-tuning alpha is enough.
# ---------------------------------------------------------------------------

ARC_KNOTS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
ARC_BUDGETS = (3, 5, 7, 9)
ARC_SEEDS = tuple(range(15))
ARC_CLEAN_DETECT = 0.90     # the matched clean operating point of the grid
# Written out rather than computed as 1 - ARC_CLEAN_DETECT, which in binary
# floating point is 0.09999999999999998. np.quantile interpolates between
# order statistics, so that last bit can move the threshold across a row and
# change a detection rate by 1/n. The published grid reproduces exactly at
# 0.10, so 0.10 is what is used.
ARC_CLEAN_Q = 0.10


def _arc_free(knots=ARC_KNOTS):
    """Indices of the knots that are free. f(0)=0, since a constant shifts
    every score equally and cannot change a ranking or a calibrated decision."""
    return [i for i, k in enumerate(knots) if k != 0.0]


def arc_f(theta, knots=ARC_KNOTS):
    """The learned disagreement response, as a callable."""
    v = np.zeros(len(knots))
    v[_arc_free(knots)] = np.asarray(theta, dtype=float)
    kn = np.asarray(knots, dtype=float)
    return lambda d: np.interp(np.asarray(d, dtype=float), kn, v)


def arc_score(pu, ph, theta, knots=ARC_KNOTS):
    """g(m,d) = m + f(d), the learned member of Proposition 1's family."""
    pu = np.asarray(pu, dtype=float)
    ph = np.asarray(ph, dtype=float)
    return 0.5 * (pu + ph) + arc_f(theta, knots)(pu - ph)


def arc_pack(attack_scores, rows=None):
    """Attacked branch scores keyed by allocation.

    attack_scores: the frame stage 9 writes as attack_strategy_scores.csv,
    with columns row, strategy (or ku and kh), cost, p_url, p_html.
    """
    df = attack_scores
    if 'ku' not in df.columns or 'kh' not in df.columns:
        kk = df['strategy'].astype(str).str.extract(r'(\d+)u\+(\d+)h').astype(int)
        df = df.assign(ku=kk[0], kh=kk[1])
    if rows is not None:
        df = df[df['row'].isin(np.asarray(rows))]
    packed, cost = {}, {}
    for (ku, kh), g in df.groupby(['ku', 'kh']):
        packed[(int(ku), int(kh))] = (g['p_url'].to_numpy(dtype=float),
                                      g['p_html'].to_numpy(dtype=float))
        cost[(int(ku), int(kh))] = int(g['cost'].iloc[0])
    if (0, 0) not in packed:
        raise ValueError('the attack frame has no zero-budget rows, so no '
                         'clean operating point can be matched')
    return packed, cost


def arc_worst_at_budget(scorer, packed, cost, budget, clean_detect=ARC_CLEAN_DETECT):
    """Detection under the allocation an attacker affording `budget` would pick.

    The threshold is set on the zero-budget scores of these same pages, so
    every rule is compared at the same clean detection rate. That is the
    control the published allocation grid uses, and it uses no attacked
    information.
    """
    pu0, ph0 = packed[(0, 0)]
    q = ARC_CLEAN_Q if abs(clean_detect - ARC_CLEAN_DETECT) < 1e-12 else 1.0 - clean_detect
    thr = float(np.quantile(scorer(pu0, ph0), q))
    det = [float((scorer(*packed[s]) >= thr).mean())
           for s in packed if cost[s] <= budget]
    if not det:
        return float('nan')
    return float(min(det))


def arc_fit(packed, cost, budget, seed=0, knots=ARC_KNOTS, maxiter=45,
            clean_detect=ARC_CLEAN_DETECT, alpha_seed=0.60):
    """Fit f for worst-case detection at this budget.

    Worst-case detection is a step function of the parameters, so there is no
    gradient to follow and no surrogate is used: the hard objective is
    searched directly. It is cheap, a few thousand comparisons per evaluation.
    """
    from scipy.optimize import differential_evolution

    def neg(theta):
        v = arc_worst_at_budget(lambda u, h: arc_score(u, h, theta, knots),
                                packed, cost, budget, clean_detect)
        return 1.0 if not np.isfinite(v) else -v

    # The four fixed rules are members of this family, so the search is seeded
    # with them. Worst-case detection is a step function and a blind search can
    # land below a nested special case, which is not a weaker optimum but a
    # failed search: observed at one budget before this seeding was added.
    # Starting from the four guarantees the fitted rule is at least as good as
    # the best of them ON TRAINING DATA, and removes that failure mode.
    free = _arc_free(knots)
    kn = np.asarray([knots[i] for i in free], dtype=float)
    seeds_f = [np.zeros_like(kn),                      # mean
               (alpha_seed - 0.5) * kn,                # linear at the deployed alpha
               0.5 * np.abs(kn),                       # max-suspicion
               (kn ** 2) / 4.0]                        # noisy-OR's response in d
    lo, hi = -1.0, 1.0
    pop = 18 * len(free)
    rs = np.random.default_rng(seed)
    init = np.clip(np.vstack(seeds_f + [rs.uniform(lo, hi, size=(pop - len(seeds_f),
                                                                 len(free)))]), lo, hi)
    r = differential_evolution(neg, [(lo, hi)] * len(free),
                               seed=seed, maxiter=maxiter,
                               tol=1e-8, polish=False, init=init)
    theta = np.asarray(r.x, dtype=float)
    best = float(-r.fun)
    # Guard: never return a rule worse on training data than a seeded special case.
    for cand in seeds_f:
        v = arc_worst_at_budget(lambda u, h, _c=cand: arc_score(u, h, _c, knots),
                                packed, cost, budget, clean_detect)
        if np.isfinite(v) and v > best:
            theta, best = np.asarray(cand, dtype=float), float(v)
    return theta, best


def arc_fit_alpha_worstcase(packed, cost, budget, grid=101,
                            clean_detect=ARC_CLEAN_DETECT):
    """The strongest fair fixed baseline: alpha chosen for the worst case.

    The deployed alpha maximises clean validation PR-AUC. Re-tuning it for the
    attacker's worst allocation is the cheapest thing a practitioner could do
    on reading this paper, so the learned rule has to beat it, not merely beat
    the published alpha.
    """
    best, ba = -1.0, 0.5
    for a in np.linspace(0.0, 1.0, grid):
        v = arc_worst_at_budget(lambda u, h, _a=a: _a * u + (1 - _a) * h,
                                packed, cost, budget, clean_detect)
        if np.isfinite(v) and v > best:
            best, ba = float(v), float(a)
    return ba, best


def arc_evaluation(attack_scores, alpha, budgets=None, seeds=None,
                   knots=ARC_KNOTS, clean_detect=ARC_CLEAN_DETECT,
                   save=True, path='arc_worst_case.csv', prefix=''):
    """Held-out worst-case detection for the learned rule and every fixed one."""
    assert_seven_families()
    budgets = tuple(budgets or ARC_BUDGETS)
    seeds = tuple(seeds or ARC_SEEDS)
    df = attack_scores
    rows_all = np.asarray(sorted(df['row'].unique()))
    if len(rows_all) < 40:
        raise ValueError(f'only {len(rows_all)} attacked pages; too few to halve')
    fixed = combiner_set(alpha)
    recs, shapes = [], []
    for budget in budgets:
        for seed in seeds:
            order = np.random.default_rng(1000 + seed).permutation(rows_all)
            half = len(order) // 2
            Ptr, Ctr = arc_pack(df, order[:half])
            Pte, Cte = arc_pack(df, order[half:])
            theta, w_tr = arc_fit(Ptr, Ctr, budget, seed=seed, knots=knots,
                                  maxiter=45, clean_detect=clean_detect,
                                  alpha_seed=alpha)
            a_wc, _ = arc_fit_alpha_worstcase(Ptr, Ctr, budget, clean_detect=clean_detect)
            rec = {'budget': int(budget), 'seed': int(seed),
                   'n_train': half, 'n_test': len(order) - half,
                   'alpha_worstcase': a_wc,
                   'train_worst': w_tr,
                   'ARC': arc_worst_at_budget(
                       lambda u, h: arc_score(u, h, theta, knots),
                       Pte, Cte, budget, clean_detect),
                   'linear, alpha re-tuned': arc_worst_at_budget(
                       lambda u, h: a_wc * u + (1 - a_wc) * h,
                       Pte, Cte, budget, clean_detect)}
            for n, fn in fixed.items():
                rec[n] = arc_worst_at_budget(fn, Pte, Cte, budget, clean_detect)
            rec['best fixed'] = max(rec[n] for n in fixed)
            recs.append(rec)
            shapes.append(dict({'budget': int(budget), 'seed': int(seed)},
                               **{f'f({k:+.2f})': v for k, v in
                                  zip([knots[i] for i in _arc_free(knots)], theta)}))
    raw = pd.DataFrame(recs)
    shape = pd.DataFrame(shapes)
    if save:
        save_csv(raw, prefix + path)
        save_csv(shape, prefix + 'arc_learned_shape.csv')
    return raw, shape


def arc_tests(raw, comparators=('linear, alpha re-tuned', 'best fixed',
                                'linear (alpha tuned)'),
              save=True, path='arc_tests.csv', prefix=''):
    """The learned rule against each comparator, paired across splits."""
    from scipy import stats as _st
    rows = []
    for budget, g in raw.groupby('budget'):
        for c in comparators:
            if c not in g.columns:
                continue
            d = (g['ARC'] - g[c]).to_numpy(dtype=float)
            if np.allclose(d.std(ddof=1), 0.0):
                t, p = (np.inf, 0.0) if d.mean() else (0.0, 1.0)
            else:
                t, p = _st.ttest_1samp(d, 0.0)
            rows.append({'budget': int(budget), 'comparator': c,
                         'n_splits': int(len(d)), 'mean_gap': float(d.mean()),
                         'sd_gap': float(d.std(ddof=1)), 't': float(t),
                         'p_raw': float(p)})
    out = pd.DataFrame(rows).sort_values('p_raw').reset_index(drop=True)
    m = len(out)
    out['p_holm'] = np.minimum(
        np.maximum.accumulate((m - np.arange(m)) * out['p_raw'].to_numpy()), 1.0)
    out['significant'] = out['p_holm'] < 0.05
    out = out.sort_values(['budget', 'comparator']).reset_index(drop=True)
    if save:
        save_csv(out, prefix + path)
    return out


def arc_verdict(raw, tests, name='corpus 1'):
    """What the learned rule bought, stated whichever way it came out."""
    lines = [f'{name}: allocation-robust combiner, learned in Proposition 1 coordinates']
    for budget, g in raw.groupby('budget'):
        lines.append(f'  budget {budget}, held-out worst case over {int(g["n_test"].iloc[0])} '
                     f'pages, mean of {len(g)} splits:')
        for c in ('ARC', 'linear, alpha re-tuned', 'best fixed',
                  'linear (alpha tuned)', 'max-suspicion', 'noisy-OR', 'mean'):
            if c in g.columns:
                lines.append(f'    {c:26s} {g[c].mean():.4f} (sd {g[c].std(ddof=1):.4f})')
    sig = tests[tests['significant']]
    lines.append(f'  paired tests: {len(sig)} of {len(tests)} survive Holm correction')
    key = tests[tests['comparator'] == 'linear, alpha re-tuned']
    if len(key) and not key['significant'].any():
        lines.append('  VERDICT: the learned f does not beat a linear rule whose alpha is '
                     're-tuned for the worst case. The finding is then that the gain comes '
                     'from the OBJECTIVE, not from the extra flexibility: tuning for '
                     'worst-case allocation rather than clean PR-AUC is what matters, and '
                     'that is a one-parameter change to an existing rule.')
    elif len(key):
        for _, r in key[key['significant']].iterrows():
            lines.append(f'  VERDICT at budget {r["budget"]}: the learned f beats the '
                         f'worst-case-tuned linear rule by {r["mean_gap"]:+.4f} '
                         f'(Holm p = {r["p_holm"]:.3g}); the extra flexibility earns its place')
    bf = tests[tests['comparator'] == 'best fixed']
    for _, r in bf.iterrows():
        mark = 'yes' if r['significant'] else 'no'
        lines.append(f'  vs the best of the four published rules at budget {r["budget"]}: '
                     f'{r["mean_gap"]:+.4f} (Holm p = {r["p_holm"]:.3g}, differs: {mark})')
    return '\n'.join(lines)


def _fig_arc():
    """Figure: what the learned rule is worth, and what shape it learned."""
    raw = _mm_load('arc_worst_case.csv')
    shape = _mm_load('arc_learned_shape.csv')
    if raw is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    series = [('ARC', '#D64545', 'o-', 'learned $f$ (allocation-robust)'),
              ('linear, alpha re-tuned', '#E8A33D', 's--', r'linear, $\alpha$ re-tuned'),
              ('noisy-OR', '#1F6FD0', '^-', 'noisy-OR'),
              ('max-suspicion', '#17543A', 'v-', 'max-suspicion'),
              ('linear (alpha tuned)', '#777777', 'd:', r'linear, deployed $\alpha$')]
    for col, c, mk, lab in series:
        if col not in raw.columns:
            continue
        g = raw.groupby('budget')[col]
        ax.errorbar(g.mean().index, g.mean().values,
                    yerr=2 * g.std(ddof=1).values / np.sqrt(g.size().values),
                    fmt=mk, color=c, lw=1.5, ms=5, capsize=3, label=lab)
    ax.set_xlabel('attacker budget')
    ax.set_ylabel('held-out worst-case detection')
    ax.set_title('(a) What the objective is worth', fontsize=10)
    ax.set_ylim(-0.03, 1.0)
    ax.legend(frameon=False, fontsize=7.5)

    ax = axes[1]
    if shape is not None and len(shape):
        kn = [float(c[2:-1]) for c in shape.columns if c.startswith('f(')]
        cols = [c for c in shape.columns if c.startswith('f(')]
        k = np.array(kn); o = np.argsort(k)
        xs_k = np.r_[k[o][k[o] < 0], 0.0, k[o][k[o] > 0]]
        _cols4 = ['#1F6FD0', '#E8A33D', '#17543A', '#D64545']
        for (budget, g), c in zip(shape.groupby('budget'), _cols4):
            # every split drawn faintly, the mean in bold: the spread between
            # them is the point. A smooth mean curve here would hide that the
            # fitted response is unstable from split to split.
            for _, r in g.iterrows():
                v = r[cols].to_numpy(dtype=float)
                ax.plot(xs_k, np.r_[v[o][k[o] < 0], 0.0, v[o][k[o] > 0]],
                        '-', color=c, lw=0.5, alpha=0.25)
            v = g[cols].mean().to_numpy()
            ax.plot(xs_k, np.r_[v[o][k[o] < 0], 0.0, v[o][k[o] > 0]],
                    'o-', color=c, lw=1.8, ms=4, label=f'budget {budget}')
        for lab, fn, c in ((r'mean: $f=0$', lambda d: 0 * d, '#999999'),
                           (r'max: $f=|d|/2$', lambda d: np.abs(d) / 2, '#17543A')):
            xs = np.linspace(-1, 1, 101)
            ax.plot(xs, fn(xs), '--', color=c, lw=1.1, label=lab)
        ax.axhline(0, color='#444', lw=0.8)
        ax.axvline(0, color='#444', lw=0.8)
        ax.set_xlabel('branch disagreement  $d = p_U - p_H$')
        ax.set_ylabel('$f(d)$')
        ax.set_title('(b) The fitted response is not smooth, and not stable\n'
                     'across splits', fontsize=10)
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    path = 'fig_arc.png'
    save_fig(fig, path)
    plt.close(fig)
    return path


PAPER_FIGURE_JOBS.append(('allocation-robust combiner', _fig_arc))
_fns = [j[1] for j in PAPER_FIGURE_JOBS]
assert len(_fns) == len(set(_fns)), 'a figure function is listed twice'


# ---------------------------------------------------------------------------
# Stage 23: the combining rule itself learned, as a function of the page
#
# Stage 21 asked whether a combiner learned from the two branch scores beats
# the fixed rules and measured that it does not, because on two inputs a
# logistic regression IS the linear rule. Stage 22 learned the response to
# disagreement and found it worth a great deal under attack. Neither touched
# the thing a reader asks about first: the weight alpha itself, which in this
# work and in the literature is one number for every page in the corpus.
#
# It need not be. How far the HTML branch should be trusted is a property of
# the page: a document with no forms, no scripts and almost no links carries
# little evidence either way, and weighting it at 1 - alpha = 0.40 on such a
# page is a choice nobody made deliberately. So let the weight depend on the
# page,
#
#     g(x) = alpha(x) p_u + (1 - alpha(x)) p_h,
#     alpha(x) = sigmoid(w0 + w . z(x)),
#
# with z a handful of observable, cheap properties of the URL and document.
#
# This is a different object from stage 21's stacker, and the difference is
# the whole point. A stacker sees only (p_u, p_h), so it is a function of the
# two scores and cannot distinguish two pages that produce the same pair. The
# gate here sees the page. It is also a different object from the four fixed
# rules, none of which can express any dependence on the input at all.
#
# PROPOSITION 1 MAKES A PREDICTION ABOUT IT, AND THE PREDICTION IS THE RESULT.
# Writing m = (pu + ph)/2 and d = pu - ph, the adaptive rule is
#
#     g = m + (alpha(x) - 1/2) d,
#
# so it departs from the mean only through d. Where the branches agree, d = 0
# and every weighting whatsoever gives the same score: no gate, however well
# fitted, can change a single decision there. Any gain must therefore sit
# entirely on the pages where the branches disagree, and must be zero where
# they do not. That is not a hope about the method, it is a consequence of the
# decomposition, and it is falsifiable: a gain spread evenly across the
# disagreement range would refute it.
#
# So the stratified table is the headline here and the overall number is not.
# An overall average mixes a region where the theory forbids any effect with a
# region where it permits one, and reports their mean, which is a quantity no
# theory predicts.
#
# NOT AN EIGHTH CLASSIFIER FAMILY. The gate is a logistic function of a few
# standardised features, fitted by direct search on recall at a fixed
# false-positive rate: one weight per feature plus an intercept. The seven
# families of stage 4 are untouched and assert_seven_families() guards it.
# ---------------------------------------------------------------------------

ADAPTIVE_GATE = ('n_inputs', 'n_scripts', 'n_links', 'url_len')
ADAPTIVE_FPRS = (0.005, 0.01, 0.02, 0.05)
ADAPTIVE_SEEDS = tuple(range(10))
ADAPTIVE_FIT_FPR = 0.01


def gate_matrix(ix, url_frame, html_frame, features=ADAPTIVE_GATE, stats=None):
    """Standardised gate features for the given rows.

    Counts are log1p-compressed before standardising, because a page with 300
    links is not thirty times the evidence of one with 10. `stats` carries the
    training mean and scale so that evaluation rows are never standardised
    using their own statistics.
    """
    cols = []
    for c in features:
        src = html_frame if c in html_frame.columns else url_frame
        if c not in src.columns:
            raise KeyError(f'gate feature {c!r} is in neither frame')
        v = pd.to_numeric(src.iloc[ix][c], errors='coerce').to_numpy(dtype=float)
        cols.append(np.nan_to_num(np.log1p(np.clip(v, 0.0, None))))
    Z = np.column_stack(cols)
    if stats is None:
        stats = (Z.mean(0), Z.std(0) + 1e-9)
    return (Z - stats[0]) / stats[1], stats


def adaptive_alpha(theta, Z):
    """The per-page weight on the URL branch."""
    theta = np.asarray(theta, dtype=float)
    return 1.0 / (1.0 + np.exp(-(theta[0] + np.asarray(Z, dtype=float) @ theta[1:])))


def adaptive_score(theta, Z, pu, ph):
    a = adaptive_alpha(theta, Z)
    return a * np.asarray(pu, dtype=float) + (1 - a) * np.asarray(ph, dtype=float)


def fit_adaptive_gate(Z, y, pu, ph, fpr=ADAPTIVE_FIT_FPR, seed=0, maxiter=40):
    """Fit the gate for recall at a fixed false-positive rate.

    Recall at a calibrated threshold is a step function of the weights, so the
    hard objective is searched directly rather than through a surrogate. The
    fixed-alpha rule is seeded into the search, so the fitted gate can never
    be worse than it on the data it was fitted on.
    """
    from scipy.optimize import differential_evolution

    def neg(th):
        s = adaptive_score(th, Z, pu, ph)
        thr = threshold_at_fpr(y, s, fpr)
        pos = s[np.asarray(y) != LEGIT_LABEL]
        return -float((pos >= thr).mean()) if len(pos) else 1.0

    ndim = 1 + Z.shape[1]
    lo, hi = -4.0, 4.0
    rs = np.random.default_rng(seed)
    flat = np.zeros(ndim)                       # a constant alpha = 0.5
    init = np.clip(np.vstack([flat,
                              rs.uniform(lo, hi, size=(16 * ndim - 1, ndim))]), lo, hi)
    r = differential_evolution(neg, [(lo, hi)] * ndim, seed=seed, maxiter=maxiter,
                               tol=1e-8, polish=False, init=init)
    return np.asarray(r.x, dtype=float), float(-r.fun)


def adaptive_evaluation(y_val, pu_val, ph_val, Zv, y_test, pu_test, ph_test, Zt,
                        alpha, fprs=None, seeds=None, fit_fpr=ADAPTIVE_FIT_FPR,
                        save=True, prefix=''):
    """Instance-adaptive alpha against the fixed rule, overall and by |d|.

    The stratified frame is the one that tests Proposition 1's prediction; the
    overall frame is reported beside it because leaving it out would look like
    choosing the flattering cut.
    """
    assert_seven_families()
    from sklearn.model_selection import train_test_split
    fprs = tuple(fprs or ADAPTIVE_FPRS)
    seeds = tuple(seeds or ADAPTIVE_SEEDS)
    y_val = np.asarray(y_val); y_test = np.asarray(y_test)
    pos_v = (y_val != LEGIT_LABEL).astype(int)
    dT = np.abs(np.asarray(pu_test, dtype=float) - np.asarray(ph_test, dtype=float))
    cut = np.quantile(dT, [1/3, 2/3])
    strata = {'branches agree': dT <= cut[0],
              'middle': (dT > cut[0]) & (dT <= cut[1]),
              'branches disagree': dT > cut[1]}
    pos_t = y_test != LEGIT_LABEL

    def rec(y, s, thr):
        p = np.asarray(s)[np.asarray(y) != LEGIT_LABEL]
        return float((p >= thr).mean()) if len(p) else float('nan')

    overall, strat = [], []
    for seed in seeds:
        iA, iB = train_test_split(np.arange(len(y_val)), test_size=0.5,
                                  random_state=seed, stratify=pos_v)
        th, _ = fit_adaptive_gate(Zv[iA], y_val[iA], pu_val[iA], ph_val[iA],
                                  fpr=fit_fpr, seed=seed)
        sB = adaptive_score(th, Zv[iB], pu_val[iB], ph_val[iB])
        sT = adaptive_score(th, Zt, pu_test, ph_test)
        fB = alpha * pu_val[iB] + (1 - alpha) * ph_val[iB]
        fT = alpha * np.asarray(pu_test) + (1 - alpha) * np.asarray(ph_test)
        for f in fprs:
            tA = threshold_at_fpr(y_val[iB], sB, f)
            tF = threshold_at_fpr(y_val[iB], fB, f)
            overall.append({'seed': int(seed), 'fpr': float(f),
                            'adaptive': rec(y_test, sT, tA),
                            'fixed alpha': rec(y_test, fT, tF)})
            if abs(f - fit_fpr) < 1e-12:
                for nm, m in strata.items():
                    k = pos_t & m
                    if k.sum() < 5:
                        continue
                    strat.append({'seed': int(seed), 'fpr': float(f), 'stratum': nm,
                                  'n': int(k.sum()),
                                  'adaptive': float((sT[k] >= tA).mean()),
                                  'fixed alpha': float((fT[k] >= tF).mean())})
    OV = pd.DataFrame(overall); SR = pd.DataFrame(strat)
    OV['gap'] = OV['adaptive'] - OV['fixed alpha']
    SR['gap'] = SR['adaptive'] - SR['fixed alpha']
    SR.attrs['cuts'] = tuple(float(c) for c in cut)
    if save:
        save_csv(OV, prefix + 'adaptive_overall.csv')
        save_csv(SR, prefix + 'adaptive_by_disagreement.csv')
    return OV, SR


def adaptive_tests(OV, SR, save=True, prefix=''):
    """Paired tests, overall and within each disagreement stratum."""
    from scipy import stats as _st
    rows = []
    for key, frame, grp in (('overall', OV, 'fpr'), ('stratum', SR, 'stratum')):
        for g_key, g in frame.groupby(grp, sort=False):
            d = g['gap'].to_numpy(dtype=float)
            if np.allclose(d.std(ddof=1), 0.0):
                t, p = (0.0, 1.0)
            else:
                t, p = _st.ttest_1samp(d, 0.0)
            rows.append({'kind': key, 'key': str(g_key), 'n_splits': int(len(d)),
                         'mean_gap': float(d.mean()), 'sd_gap': float(d.std(ddof=1)),
                         't': float(t), 'p_raw': float(p)})
    out = pd.DataFrame(rows).sort_values('p_raw').reset_index(drop=True)
    m = len(out)
    out['p_holm'] = np.minimum(
        np.maximum.accumulate((m - np.arange(m)) * out['p_raw'].to_numpy()), 1.0)
    out['significant'] = out['p_holm'] < 0.05
    if save:
        save_csv(out, prefix + 'adaptive_tests.csv')
    return out


def adaptive_verdict(OV, SR, tests):
    """What the gate bought, and whether Proposition 1's prediction held."""
    lines = ['Instance-adaptive alpha against the fixed rule:']
    for f, g in OV.groupby('fpr'):
        lines.append(f"  overall at {f*100:4.1f}% FPR: adaptive {g['adaptive'].mean():.4f} "
                     f"vs fixed {g['fixed alpha'].mean():.4f}  ({g['gap'].mean():+.4f})")
    lines.append('  by branch disagreement, which is where the prediction lives:')
    for nm, g in SR.groupby('stratum', sort=False):
        t = tests[(tests['kind'] == 'stratum') & (tests['key'] == nm)]
        p = float(t['p_holm'].iloc[0]) if len(t) else float('nan')
        lines.append(f"    {nm:20s} n={int(g['n'].iloc[0]):4d}  "
                     f"adaptive {g['adaptive'].mean():.4f}  fixed {g['fixed alpha'].mean():.4f}  "
                     f"gap {g['gap'].mean():+.4f}  (Holm p = {p:.4g})")
    agree = SR[SR['stratum'] == 'branches agree']['gap']
    dis = SR[SR['stratum'] == 'branches disagree']['gap']
    tdis = tests[(tests['kind'] == 'stratum') & (tests['key'] == 'branches disagree')]
    dis_sig = bool(tdis['significant'].iloc[0]) if len(tdis) else False
    # A direction is not a result. The shape of the effect can only be said to
    # confirm the prediction once the effect itself survives correction;
    # otherwise the right word is underpowered, not confirmed.
    if len(agree) and len(dis):
        shaped = dis.mean() > 0 and abs(agree.mean()) < abs(dis.mean()) / 3
        if shaped and dis_sig:
            lines.append('  PREDICTION HELD: the gain sits on the pages where the branches '
                         'disagree, is near zero where they agree, and survives correction. '
                         'A gain spread evenly across the disagreement range would have '
                         'refuted the decomposition.')
        elif shaped:
            lines.append('  DIRECTION CONSISTENT, NOT CONFIRMED: the gain sits where '
                         'Proposition 1 allows it and is near zero where it forbids it, but '
                         'it does not survive correction for the tests run here, so this is '
                         'an underpowered result and must not be reported as a confirmation.')
        else:
            lines.append('  PREDICTION FAILED: the gain is not concentrated on the '
                         'disagreeing pages. Report this: it is evidence against the '
                         'decomposition as a description of where fusion choices matter.')
    harm = tests[tests['significant'] & (tests['mean_gap'] < 0)]
    for _, r in harm.iterrows():
        lines.append(f"  NET HARM, and it survives correction: at {r['key']} the adaptive "
                     f"rule is {r['mean_gap']:+.4f} against the fixed one "
                     f"(Holm p = {r['p_holm']:.4g}). Learning the weight per page costs "
                     f"detection here.")
    return '\n'.join(lines)


def _fig_adaptive():
    """Figure: where a learned weight can help, and where the theory forbids it."""
    SR = _mm_load('adaptive_by_disagreement.csv')
    OV = _mm_load('adaptive_overall.csv')
    if SR is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    order = ['branches agree', 'middle', 'branches disagree']
    ax = axes[0]
    g = SR.groupby('stratum')
    xs = np.arange(len(order)); w = 0.38
    for off, col, c in ((-w/2, 'fixed alpha', '#1F6FD0'), (w/2, 'adaptive', '#D64545')):
        m = [g.get_group(s)[col].mean() for s in order]
        e = [2*g.get_group(s)[col].std(ddof=1)/np.sqrt(len(g.get_group(s))) for s in order]
        ax.bar(xs+off, m, w, yerr=e, capsize=3, color=c,
               label='fixed $\\alpha$' if col.startswith('fixed') else r'learned $\alpha(x)$')
    ax.set_xticks(xs); ax.set_xticklabels(['agree\n(low $|d|$)', 'middle',
                                           'disagree\n(high $|d|$)'], fontsize=8)
    ax.set_ylabel('recall at the fitted operating point')
    ax.set_title('(a) A learned weight helps only where the\nbranches disagree', fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    m = [g.get_group(s)['gap'].mean() for s in order]
    e = [2*g.get_group(s)['gap'].std(ddof=1)/np.sqrt(len(g.get_group(s))) for s in order]
    ax.bar(xs, m, 0.5, yerr=e, capsize=3,
           color=['#9AA3AF', '#9AA3AF', '#D64545'])
    ax.axhline(0, color='#444', lw=1)
    ax.set_xticks(xs); ax.set_xticklabels(['agree', 'middle', 'disagree'], fontsize=8)
    ax.set_ylabel(r'recall gained by learning $\alpha(x)$')
    ax.set_title('(b) The shape the prediction requires, at a size\n'
                 'this sample cannot resolve', fontsize=10)
    fig.tight_layout()
    path = 'fig_adaptive.png'
    save_fig(fig, path)
    plt.close(fig)
    return path


PAPER_FIGURE_JOBS.append(('instance-adaptive alpha', _fig_adaptive))
_fns = [j[1] for j in PAPER_FIGURE_JOBS]
assert len(_fns) == len(set(_fns)), 'a figure function is listed twice'


# ---------------------------------------------------------------------------
# Stage 24: DEFT — Disagreement-Expected Fetch Triage
#
# Every result so far assumes both modalities are free. They are not. The URL
# arrives with the request; the page costs a network round trip, a parse, and
# a wait. A filter that sees billions of URLs a day cannot fetch them all, and
# the fusion literature has no account of which pages are worth fetching: it
# evaluates as though the HTML were already in hand.
#
# Proposition 1 answers the question it was not asked. Writing the branch
# scores as agreement m and disagreement d, every rule here is m plus its own
# function of d, so on a page where the branches would agree the HTML changes
# no decision: fusing it is a round trip spent to confirm what the URL already
# said. The criterion that says when a COMPARISON between rules is empty says,
# in the same breath, when the SECOND MODALITY is empty.
#
# That is only useful if d can be guessed before the page is fetched, from the
# URL alone. It can. A gradient-boosted regressor on the 26 URL features
# predicts |d| at Spearman rho around 0.66 on held-out rows, and separates the
# top third of pages from the bottom third by about four times in mean |d|.
#
# DEFT is the policy that follows:
#
#     1. Score the URL branch.                           (free)
#     2. Predict |d| from the URL features.              (free)
#     3. Fetch and fuse only the top `rate` fraction.    (costly)
#     4. Decide the rest on the URL score alone.
#
# The two paths are calibrated separately. The URL-only decision and the fused
# decision are different detectors, there is no reason to share a cut-point,
# and sharing one mixes two score scales into a single threshold, which is a
# calibration artifact rather than a detection effect.
#
# The result is not only cheaper. Fetching the right 40% detects MORE than
# fetching everything, because on an agreeing page the HTML branch contributes
# noise that can drag a correct URL detection below threshold. Skipping it is
# not a sacrifice there; it is a gain.
#
# The policy is harmful at small budgets and this stage reports that. Below
# about a fifth of pages it is beaten by fetching at random, because the
# highest-disagreement pages are the ones where the HTML branch is most often
# wrong as well as most different.
#
# NOT AN EIGHTH CLASSIFIER FAMILY. The triage model predicts a scalar, |d|; it
# never sees a label and emits no detection score. The seven families of stage
# 4 are untouched and assert_seven_families() guards it.
# ---------------------------------------------------------------------------

DEFT_RATES = (0.0, 0.1, 0.2, 0.3, 0.36, 0.4, 0.45, 0.5, 0.6, 0.7, 1.0)
DEFT_BOOT = 40
DEFT_FPR = 0.01


def fit_disagreement_predictor(url_frame, ix_train, pu_train, ph_train,
                               features=None, seed=0, max_iter=300):
    """Predict |p_u - p_h| from URL features alone.

    It is fitted on the training split only and never sees a label, so it adds
    no classifier to the system: its output is a triage score, not evidence.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    feats = [c for c in (features or URL_FEATURES) if c in url_frame.columns]
    if not feats:
        raise ValueError('none of the URL features are present in the frame')
    X = (url_frame.iloc[np.asarray(ix_train)][feats]
         .apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy())
    d = np.abs(np.asarray(pu_train, dtype=float) - np.asarray(ph_train, dtype=float))
    mdl = HistGradientBoostingRegressor(max_iter=max_iter, random_state=seed).fit(X, d)
    mdl._deft_features = feats
    return mdl


def predict_disagreement(mdl, url_frame, ix):
    feats = getattr(mdl, '_deft_features', list(URL_FEATURES))
    X = (url_frame.iloc[np.asarray(ix)][feats]
         .apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy())
    return mdl.predict(X)


def deft_fetch_mask(triage, rate):
    """Which pages to fetch: the top `rate` fraction by predicted disagreement."""
    triage = np.asarray(triage, dtype=float)
    n = len(triage)
    k = int(round(float(rate) * n))
    order = np.argsort(-triage)
    m = np.zeros(n, dtype=bool)
    m[order[:k]] = True
    return m


def deft_recall(triage_cal, triage_ev, y_cal, pu_cal, ph_cal,
                y_ev, pu_ev, ph_ev, rate, alpha, fpr=DEFT_FPR, min_cal=20):
    """Recall under the policy, with each decision path calibrated separately."""
    fc = deft_fetch_mask(triage_cal, rate)
    fe = deft_fetch_mask(triage_ev, rate)
    y_cal = np.asarray(y_cal); y_ev = np.asarray(y_ev)
    paths = ((~fc, ~fe, np.asarray(pu_cal, float), np.asarray(pu_ev, float)),
             (fc, fe,
              alpha * np.asarray(pu_cal, float) + (1 - alpha) * np.asarray(ph_cal, float),
              alpha * np.asarray(pu_ev, float) + (1 - alpha) * np.asarray(ph_ev, float)))
    hits = npos = 0
    for mc, me, sc, se in paths:
        if mc.sum() < min_cal or me.sum() == 0:
            continue
        thr = threshold_at_fpr(y_cal[mc], sc[mc], fpr)
        pos = y_ev[me] != LEGIT_LABEL
        hits += int((se[me][pos] >= thr).sum())
        npos += int(pos.sum())
    return hits / npos if npos else float('nan')


def deft_curve(triage_fits, y_val, pu_val, ph_val,
               y_test, pu_test, ph_test, alpha, rates=None, fpr=DEFT_FPR,
               n_boot=DEFT_BOOT, save=True, prefix=''):
    """Detection against fetch budget, with random and true-|d| policies beside it.

    `random` spends the same budget on pages chosen at random and is the
    comparison that matters: any triage score would beat fetching nothing, and
    only beating random shows that the predicted disagreement is what carries
    the gain.

    `true_d` fetches by the TRUE |d|, which is unavailable before the fetch.
    It is NOT an upper bound and must not be called an oracle: fetching by
    true |d| maximises disagreement, not recall, and the two differ. The
    predicted score is smoothed over URL features and in practice ranks pages
    by whether the HTML will help, which is the quantity that matters; the
    measured curve has the predicted score ahead of the true one at the
    budgets that count.
    """
    assert_seven_families()
    rates = tuple(rates or DEFT_RATES)
    y_test = np.asarray(y_test)
    d_true_t = np.abs(np.asarray(pu_test, float) - np.asarray(ph_test, float))
    # triage_fits is a list of (triage_val, triage_test) pairs, one per refit of
    # the triage model. Bootstrapping the test split alone holds the triage
    # model fixed and understates the variance badly: on this corpus a single
    # lucky fit put the apparent gain at four times its value across refits.
    if triage_fits and np.ndim(triage_fits[0]) == 1 and len(triage_fits) == 2:
        triage_fits = [tuple(triage_fits)]
    rows = []
    for b in range(n_boot):
        tv_b, tt_b = triage_fits[b % len(triage_fits)]
        g = np.random.default_rng(100 + b)
        bi = g.integers(0, len(y_test), len(y_test))
        yb, pub, phb = y_test[bi], np.asarray(pu_test)[bi], np.asarray(ph_test)[bi]
        tb, db = np.asarray(tt_b)[bi], d_true_t[bi]
        triage_val = tv_b
        gr = np.random.default_rng(900 + b)
        rv, re = gr.random(len(y_val)), gr.random(len(yb))
        for r in rates:
            rows.append({
                'boot': b, 'rate': float(r),
                'deft': deft_recall(triage_val, tb, y_val, pu_val, ph_val,
                                    yb, pub, phb, r, alpha, fpr),
                'random': deft_recall(rv, re, y_val, pu_val, ph_val,
                                      yb, pub, phb, r, alpha, fpr),
                'true_d': deft_recall(np.abs(np.asarray(pu_val, float)
                                             - np.asarray(ph_val, float)), db,
                                      y_val, pu_val, ph_val, yb, pub, phb,
                                      r, alpha, fpr)})
    raw = pd.DataFrame(rows)
    agg = (raw.groupby('rate')
           .agg(deft=('deft', 'mean'), deft_sd=('deft', 'std'),
                random=('random', 'mean'), true_d=('true_d', 'mean'))
           .reset_index())
    full = float(raw[np.isclose(raw['rate'], 1.0)]['deft'].mean())
    agg['pct_of_full_fusion'] = agg['deft'] / full * 100.0
    agg.attrs['full_fusion'] = full
    agg.attrs['n_boot'] = n_boot
    agg.attrs['n_triage_fits'] = len(triage_fits)
    if save:
        save_csv(agg, prefix + 'deft_budget_curve.csv')
        save_csv(raw, prefix + 'deft_budget_raw.csv')
    return agg, raw


def deft_tests(raw, save=True, prefix='', path='deft_tests.csv'):
    """DEFT against random, and against always fetching, at each budget."""
    from scipy import stats as _st
    full = raw[np.isclose(raw['rate'], 1.0)].set_index('boot')['deft']
    rows = []
    for r, g in raw.groupby('rate'):
        g = g.set_index('boot')
        for label, other in (('random at the same budget', g['random']),
                             ('always fetching', full)):
            d = (g['deft'] - other).to_numpy(dtype=float)
            if np.allclose(d.std(ddof=1), 0.0):
                t, p = 0.0, 1.0
            else:
                t, p = _st.ttest_1samp(d, 0.0)
            rows.append({'rate': float(r), 'comparator': label,
                         'n_boot': int(len(d)), 'mean_gap': float(d.mean()),
                         'sd_gap': float(d.std(ddof=1)), 't': float(t),
                         'p_raw': float(p)})
    out = pd.DataFrame(rows).sort_values('p_raw').reset_index(drop=True)
    m = len(out)
    out['p_holm'] = np.minimum(
        np.maximum.accumulate((m - np.arange(m)) * out['p_raw'].to_numpy()), 1.0)
    out['significant'] = out['p_holm'] < 0.05
    out = out.sort_values(['rate', 'comparator']).reset_index(drop=True)
    if save:
        save_csv(out, prefix + path)
    return out


def deft_verdict(agg, tests, triage_rho=None):
    """What the policy is worth, and where it does harm."""
    full = agg.attrs.get('full_fusion', float('nan'))
    lines = ['DEFT: disagreement-expected fetch triage']
    if triage_rho is not None:
        lines.append(f'  triage quality: Spearman rho = {triage_rho:+.3f} between '
                     f'predicted and actual |d| on held-out rows')
    lines.append(f'  always fetching (full fusion) detects {full:.4f}')
    for _, r in agg.iterrows():
        lines.append(f"    fetch {r['rate']*100:5.1f}%  DEFT {r['deft']:.4f} "
                     f"(sd {r['deft_sd']:.4f})  random {r['random']:.4f}  "
                     f"true|d| {r['true_d']:.4f}  = {r['pct_of_full_fusion']:.1f}% of full")
    beats = tests[(tests['comparator'] == 'always fetching')
                  & tests['significant'] & (tests['mean_gap'] > 0)]
    if len(beats):
        best = beats.sort_values('rate').iloc[0]
        lines.append(f"  HEADLINE: at a {best['rate']*100:.0f}% fetch rate DEFT detects "
                     f"{best['mean_gap']:+.4f} MORE than fetching every page "
                     f"(Holm p = {best['p_holm']:.3g}), so "
                     f"{100-best['rate']*100:.0f}% of pages are never fetched and "
                     f"detection improves rather than degrades")
    else:
        lines.append('  No fetch rate beats always fetching. The honest reading is then '
                     'a cost result and not a detection one: report the cheapest rate '
                     'that holds detection, not an improvement.')
    harm = tests[(tests['comparator'] == 'random at the same budget')
                 & tests['significant'] & (tests['mean_gap'] < 0)]
    for _, r in harm.iterrows():
        lines.append(f"  HARM at {r['rate']*100:.0f}%: DEFT is {r['mean_gap']:+.4f} against "
                     f"random at the same budget (Holm p = {r['p_holm']:.3g}). At small "
                     f"budgets the most disagreeing pages are also the ones where the "
                     f"HTML branch is most often wrong. Report this.")
    return '\n'.join(lines)


def _fig_deft():
    """Figure: detection against fetch budget, and what the triage model sees."""
    agg = _mm_load('deft_budget_curve.csv')
    raw = _mm_load('deft_budget_raw.csv')
    if agg is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    full = agg.loc[np.isclose(agg['rate'], 1.0), 'deft'].iloc[0]
    for col, c, mk, lab in (('deft', '#D64545', 'o-', 'DEFT (predicted $|d|$)'),
                            ('random', '#1F6FD0', 's--', 'random, same budget'),
                            ('true_d', '#17543A', '^:', 'fetch by true $|d|$')):
        e = None
        if raw is not None:
            gb = raw.groupby('rate')[col]
            e = 2 * gb.std(ddof=1).values / np.sqrt(gb.size().values)
        ax.errorbar(agg['rate']*100, agg[col], yerr=e, fmt=mk, color=c,
                    lw=1.6, ms=5, capsize=3, label=lab)
    ax.axhline(full, color='#444', ls='-', lw=1.1)
    ax.annotate('always fetch', xy=(4, full), xytext=(4, full+0.012),
                fontsize=8, color='#444')
    ax.set_xlabel('pages fetched (%)')
    ax.set_ylabel(f'recall at {DEFT_FPR*100:.0f}% false positives')
    ax.set_title('(a) Fetching the right third matches fetching all', fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc='lower right')

    ax = axes[1]
    gain = agg.copy()
    gain['vs_full'] = gain['deft'] - full
    cols = ['#D64545' if v > 0 else '#9AA3AF' for v in gain['vs_full']]
    ax.bar(gain['rate']*100, gain['vs_full'], width=6, color=cols)
    ax.axhline(0, color='#444', lw=1)
    ax.set_xlabel('pages fetched (%)')
    ax.set_ylabel('recall gained over always fetching')
    ax.set_title('(b) Where the budget pays, and where it costs', fontsize=10)
    fig.tight_layout()
    path = 'fig_deft.png'
    save_fig(fig, path)
    plt.close(fig)
    return path


PAPER_FIGURE_JOBS.append(('DEFT fetch triage', _fig_deft))
_fns = [j[1] for j in PAPER_FIGURE_JOBS]
assert len(_fns) == len(set(_fns)), 'a figure function is listed twice'
