"""Rule-based Bangla -> everyday Latin spelling ("Banglish").

Spelling choices follow a word-frequency list from the romanized training rows. Rows are never matched across forms.
"""
import re, itertools, random, difflib
from collections import Counter

CONS = dict(zip('কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়ৎ'.replace('ড়','\u09dc').replace('ঢ়','\u09dd').replace('য়','\u09df'),
    'k kh g gh ng ch chh j jh n t th d dh n t th d dh n p f b bh m j r l sh sh s h r rh y t'.split()))
VOWEL = dict(zip('অআইঈউঊঋএঐওঔ', 'o a i i u u ri e oi o ou'.split()))
SIGN = dict(zip('ািীুূৃেৈোৌ', 'a i i u u ri e oi o ou'.split()))
DIGIT = str.maketrans('০১২৩৪৫৬৭৮৯।', '0123456789.')

def units(word):
    """Split a Bangla word into [consonant sound, vowel]; vowel None = the unwritten 'o'."""
    w = word.replace('\u09a1\u09bc', '\u09dc').replace('\u09a2\u09bc', '\u09dd').replace('\u09af\u09bc', '\u09df')
    w = w.replace('অ্যা', 'আ').replace('এ্যা', 'আ').replace('\u09c7\u09be', '\u09cb').replace('\u09c7\u09d7', '\u09cc').replace('\u200c', '').replace('\u200d', '')
    out, i = [], 0
    while i < len(w):
        c = w[i]
        if c in CONS:
            s, i = [c], i + 1
            while i + 1 < len(w) and w[i] == '্' and w[i + 1] in CONS:
                s.append(w[i + 1]); i += 2
            j = ''.join(s)
            if j.startswith('ক্ষ'.replace('্', '')): son = ('kkh' if out else 'kh') + ''.join(CONS[x] for x in s[2:] if x not in 'যম')
            elif j == 'জঞ': son = 'gg' if out else 'g'
            else:
                son = CONS[s[0]]
                for x in s[1:]:
                    if x == 'য': son += 'j' if s[0] == 'র' else son if out and len(son) == 1 and w[i:i + 1] != 'া' else 'y'
                    elif x == 'ব' and s[0] not in 'মবর': son += son[0] if out and len(s) == 2 else ''
                    elif x == 'ছ' and son == 'ch': son = 'cch'
                    else: son += CONS[x]
            if i < len(w) and w[i] == '্': vow, i = '', i + 1
            elif i < len(w) and w[i] in SIGN: vow, i = SIGN[w[i]], i + 1
            else: vow = 'a' if j[1:] == 'য' and not out else None
            out.append([son, vow, len(s) > 1])
        elif c in VOWEL: out.append(['', VOWEL[c], False]); i += 1
        elif c == 'ং': out.append(['ng', '', False]); i += 1
        else: i += 1
    return out

def default(u):
    u = [x[:] for x in u]
    for k in range(len(u) - 1, -1, -1):
        if u[k][1] is None and u[k + 1:k + 2] and u[k + 1][:2] == ['', 'o']: u[k][1] = ''
        if u[k][1] is None:
            last = k == len(u) - 1
            if last: u[k][1] = 'o' if u[k][2] or k == 0 or u[k][0] == 'h' else ''
            else:
                before = k > 0 and u[k - 1][1] != '' and not u[k][2]
                after = u[k + 1][0] and u[k + 1][1] and not u[k + 1][2]
                u[k][1] = '' if before and after else 'o'
    return u

def variants(u):
    d = default(u)
    free = [k for k, x in enumerate(u) if x[1] is None and u[k + 1:k + 2] != [['', 'o', False]]][:5]
    base = [x[0] + x[1] for x in d]
    opts = []
    for k, x in enumerate(d):
        v = {x[0] + x[1]}
        if k in free: v = {x[0] + 'o', x[0]} if k else {x[0] + 'o'}
        if x[0].startswith('sh'): v |= {'s' + y[2:] for y in v}
        if x[0] == 'chh': v |= {'ch' + y[3:] for y in v}
        opts.append(sorted(v))
    return ''.join(base), {''.join(p) for p in itertools.islice(itertools.product(*opts), 512)}


def skeleton(s):
    s = s.lower()
    for a, b in [('tion', 'sn'), ('sion', 'sn'), ('ph', 'f'), ('ck', 'k'), ('ch', 'C'), ('sh', 's'), ('x', 'ks'), ('q', 'k'), ('z', 'j'),
                 ('v', 'b'), ('th', 't'), ('kh', 'k'), ('dh', 'd'), ('bh', 'b'), ('gh', 'g')]:
        s = s.replace(a, b)
    s = re.sub('c(?=[eiy])', 's', s).replace('c', 'k')
    s = re.sub('g(?=[eiy])', 'j', s)
    return re.sub('[aeiouyhw]', '', re.sub(r'(.)\1+', r'\1', s))

SUFFIX = ['', 'er', 'r', 'e', 'te', 'ke', 'ti', 'ta', 'tir', 'tar', 'tike', 'guli', 'gulo', 'gulir', 'gulor', 'gulite', 'gulike', 'der', 'ra', 'i', 'o']

def loanword(rough, english):
    """'softooyyarer' + English original -> 'software er'."""
    for suf in SUFFIX:
        stem = rough[:len(rough) - len(suf)] if suf else rough
        if len(stem) < 3 or not rough.endswith(suf): continue
        key = skeleton(stem)
        for e in english:
            if len(key) >= 2 and skeleton(e) == key and difflib.SequenceMatcher(None, stem, e.lower()).ratio() >= (0.65 if len(key) == 2 else 0.5):
                return e + (' ' + suf if suf else '')

WORD = re.compile('[\u0980-\u09e3\u09f0\u09f1\u200c\u200d]+')

class Romanizer:
    def __init__(self, texts, seed=0):
        self.known = Counter(w.lower() for t in texts for w in re.findall('[A-Za-z]+', t))
        self.prefixes = {w[:n] for w, c in self.known.items() if c > 1 for n in range(4, len(w) + 1)}
        self.cache, self.rng = {}, random.Random(seed)

    def options(self, word):
        if word not in self.cache:
            rough, v = variants(units(word))
            v = sorted(v | {x.replace('oya', 'owa') for x in v} | {x.replace('eoya', 'ewa') for x in v})
            seen = [x for x in v if x in self.known]
            if not seen:  # unseen word: the spelling whose beginning looks most familiar
                seen = [max(v, key=lambda x: (max([n for n in range(4, len(x) + 1) if x[:n] in self.prefixes], default=0), x == rough))]
            self.cache[word] = rough, seen, [self.known[x] + 1 for x in seen]
        return self.cache[word]

    def __call__(self, text, english=''):
        en = [w for w in re.findall('[A-Za-z]{3,}', english)]
        def one(m):
            rough, seen, freq = self.options(m[0])
            common = max(freq) > 20  # an everyday Bangla word, not an English one
            return (not common and loanword(rough, en)) or self.rng.choices(seen, freq)[0]
        out = WORD.sub(one, text).translate(DIGIT)
        return re.sub(r'(^|[.?!]\s+)([a-z])', lambda m: m[1] + m[2].upper(), out)


if __name__ == '__main__':
    import pandas as pd
    train = pd.read_csv('train.csv')
    romanize = Romanizer(train[train.form == 'romanized'].text)
    assert romanize('আমি কিভাবে এটি ব্যবহার করতে পারি?') == 'Ami kibhabe eti byabohar korte pari?'
    assert romanize('সফটওয়্যারের', 'the software') == 'Software er'
    assert romanize('করতে', 'create') == 'Korte'
    ext = pd.read_csv('external_v2.csv')
    ext['romanized'] = [romanize(b, e) for b, e in zip(ext.bangla, ext.text)]
    assert not ext.romanized.str.contains('[\u0980-\u09ff]').any() and ext.romanized.str.len().gt(0).all()
    ext.to_csv('external_v3.csv', index=False, encoding='utf-8-sig')
    print(ext.shape)
