"""Generate the five SDS classes in query order, with boxes or an explicit empty result for each."""

from collections import Counter

CATEGORIES = ('swimmer', 'boat', 'jetski', 'life saving appliance', 'buoy')
_LABELS = (
    ((2280, 'sw'), (18982, 'immer')),
    ((37765, 'boat'),),
    ((73904, 'jets'), (6642, 'ki')),
    ((14450, 'life'), (13997, ' saving'), (55354, ' appliance')),
    ((19644, 'bu'), (2253, 'oy')),
)
_REF, _REF_END, _OPEN, CLOSE = 152670, 152671, 152672, 152673
COMMA, SPACE, NONE, EOS = 11, 220, 6697, 151645
_BASE = 151669
NUM = tuple(range(_BASE, _BASE + 1001))
_PIECES = {_REF: '<ref>', _REF_END: '</ref>', _OPEN: '<box>', CLOSE: '</box>',
           COMMA: ',', SPACE: ' ', NONE: 'none', EOS: ''}
for _label in _LABELS:
    _PIECES.update(_label)
_HEADS = tuple((() if i == 0 else (COMMA, SPACE)) + (_REF,) +
               tuple(token for token, _ in label) + (_REF_END, _OPEN)
               for i, label in enumerate(_LABELS))
_FIRST = (NONE,) + NUM
_GAP = (SPACE,) + NUM
_SEP = (COMMA, CLOSE)
_FIXED = {i: (i,) for i in _PIECES}


def verify_vocab(tok):
    for i, part in _PIECES.items():
        if i != EOS:
            assert tok.decode([i], skip_special_tokens=False) == part, (i, part)
    assert tok.encode('<|im_end|>', add_special_tokens=False) == [EOS]
    coords = [f'<{i}>' for i in range(1001)]
    assert tok.convert_tokens_to_ids(coords) == list(NUM)
    assert tok.convert_ids_to_tokens(list(NUM)) == coords
    seq = _example()
    text, _ = inspect(seq)
    assert tok.encode(text + '<|im_end|>', add_special_tokens=False) == seq
    assert tok.decode(seq[:-1], skip_special_tokens=False,
                      clean_up_tokenization_spaces=False) == text


class Machine:
    def __init__(self):
        self.category = 0
        self.position = 0
        self.state = 'head'
        self.done = False

    def allowed(self):
        if self.done:
            return ()
        if self.state == 'head':
            return _FIXED[_HEADS[self.category][self.position]]
        if self.state == 'first':
            return _FIRST
        if self.state == 'gap':
            return _GAP
        if self.state == 'separator':
            return _SEP
        if self.state == 'blank':
            return _FIXED[CLOSE]
        if self.state == 'end':
            return _FIXED[EOS]
        return NUM

    def step(self, token):
        if token not in self.allowed():
            raise ValueError((self.category, self.state, token))
        s = self.state
        if s == 'head':
            self.position += 1
            if self.position == len(_HEADS[self.category]):
                self.state = 'first'
        elif s == 'end':
            self.done = True
            self.state = 'done'
        elif token == CLOSE:
            self.category += 1
            self.position = 0
            self.state = 'head' if self.category < len(CATEGORIES) else 'end'
        elif token == NONE:
            self.state = 'blank'
        elif token == COMMA:
            self.state = 'gap'
        elif token == SPACE:
            self.state = 'x1'
        else:
            self.state = {'first': 'y1', 'x1': 'y1', 'gap': 'y1',
                          'y1': 'x2', 'x2': 'y2', 'y2': 'separator'}[s]


def build(tok=None):
    if tok is not None:
        verify_vocab(tok)
    return Machine()


def inspect(ids):
    if len(ids) > 4096:
        raise ValueError('SDS response exceeds 4096 tokens')
    m = Machine()
    parts, coords, blanks = [], [], []
    boxes = Counter()
    bad = 0
    for token in ids:
        category = m.category
        m.step(token)
        if _BASE <= token < _BASE + len(NUM):
            n = token - _BASE
            parts.append(f'<{n}>')
            coords.append(n)
            if len(coords) == 4:
                x1, y1, x2, y2 = coords
                bad += int(x1 >= x2 or y1 >= y2)
                boxes[(category, x1, y1, x2, y2)] += 1
                coords = []
        else:
            parts.append(_PIECES[token])
            if token == NONE:
                blanks.append(CATEGORIES[category])
    if not m.done and len(ids) != 4096:
        raise ValueError('SDS response ended before the end-of-sequence token')
    total = sum(boxes.values())
    return ''.join(parts), dict(closed=m.done, blank=m.done and len(blanks)==5,
                                boxes_total=total, degenerate=bad, duplicate=total-len(boxes),
                                tail=len(coords), blank_classes=blanks)


def _example():
    box = (NUM[0], NUM[1], NUM[999], NUM[1000])
    content = [(NONE,), box + (COMMA, SPACE) + box, (NONE,), box, (NONE,)]
    return [t for h, body in zip(_HEADS, content) for t in h + body + (CLOSE,)] + [EOS]


def test():
    example = _example()
    text, d = inspect(example)
    assert [p.split('</ref>')[0] for p in text.split('<ref>')[1:]] == list(CATEGORIES)
    assert d['duplicate'] == 1 and d['boxes_total'] == 3 and d['degenerate'] == 0
    assert d['blank_classes'] == ['swimmer', 'jetski', 'buoy']
    empty = [t for h in _HEADS for t in h + (NONE, CLOSE)] + [EOS]
    assert inspect(empty)[1]['blank']
    short = list(_HEADS[0])
    for invalid in [short + [CLOSE], short + [NONE, COMMA], short + [NUM[0], CLOSE],
                    short + [EOS], short + [NONE, CLOSE, _REF], empty + [EOS], empty[:-1]]:
        try:
            inspect(invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)
    capped = (short + ([NUM[0]]*4 + [COMMA])*820)[:4096]
    d = inspect(capped)[1]
    assert not d['closed'] and d['degenerate'] == d['boxes_total'] > 0


if __name__ == '__main__':
    test()
