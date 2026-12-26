from __future__ import annotations

import re


_LEXEME = re.compile(r"<[^<>]*>|[^<>]+|[<>]")
_COORD = re.compile(r"<([0-9]{1,4})>")
_BLOCK = re.compile(r"<ref>([^<>]+)</ref>\s*<box>([^<]*(?:<[0-9]+>[^<]*)*)</box>")
_BOX = re.compile(r"(?:\s*<[0-9]{1,4}>){4}\s*")
_SEPARATOR = re.compile(r"\s*,\s*")


class _Scanner:
    def __init__(self):
        self.position = 0
        self.pending = ""
        self.label = ""
        self.ref = None
        self.in_box = False
        self.coords = []
        self.previous = None
        self.index = self.same = self.bad = 0

    def feed(self, chunk):
        text = self.pending + chunk
        tail = text.rfind("<")
        if tail >= 0 and ">" not in text[tail:] and len(text) - tail <= 16:
            self.pending, text = text[tail:], text[:tail]
        else:
            self.pending = ""
        for match in _LEXEME.finditer(text):
            piece = match[0]
            if piece == "<ref>":
                self.in_box = False
                self.ref = []
            elif piece == "</ref>":
                if self.ref is not None:
                    self.label = "".join(self.ref).strip()
                self.ref = None
            elif piece in ("<box>", "</box>"):
                self.in_box = piece == "<box>"
                self.ref = None
                self.coords.clear()
            elif self.ref is not None:
                self.ref.append(piece)
            elif self.in_box:
                number = _COORD.fullmatch(piece)
                if not number:
                    if not piece.isspace():
                        self.coords.clear()
                    continue
                self.coords.append(int(number[1]))
                if len(self.coords) == 4:
                    box = tuple(self.coords)
                    self.coords.clear()
                    self.index += 1
                    key = self.label, box
                    self.same = self.same + 1 if key == self.previous else 1
                    self.previous = key
                    invalid = box[2] <= box[0] or box[3] <= box[1]
                    self.bad = self.bad + 1 if invalid else 0
                    if self.same >= 3 or self.bad >= 3:
                        return dict(reason="repeat3" if self.same >= 3 else "invalid3",
                                    end=self.position + match.end(), box_index=self.index,
                                    same_run=self.same, invalid_run=self.bad)
        self.position += len(text)
        return None


def trigger(text):
    """Return the first trigger and the prefix boundary after the third offending box."""
    return _Scanner().feed(text)


class OnlineStop:
    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.start = self.consumed = prompt_length
        self.scanner = _Scanner()
        self.pieces = {}
        self.trigger = None

    def _decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.shape[0] != 1 or input_ids.shape[1] < self.consumed:
            raise ValueError("OnlineStop requires single-sequence greedy decoding")
        if self.trigger:
            return True
        ids = input_ids[0, self.consumed:].tolist()
        self.consumed = input_ids.shape[1]
        for token in ids:
            if token not in self.pieces:
                self.pieces[token] = self._decode([token])
            if self.scanner.feed(self.pieces[token]):
                text = self._decode(input_ids[0, self.start:].tolist())
                text = text.split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0].strip()
                self.scanner = _Scanner()
                self.trigger = self.scanner.feed(text)
                break
        return self.trigger is not None


def valid_response(text):
    text = text.strip()
    pos = 0
    while pos < len(text):
        match = _BLOCK.match(text, pos)
        if not match or not match[1].strip():
            return False
        body = match[2].strip()
        if body.lower() != "none":
            for segment in body.split(","):
                if not _BOX.fullmatch(segment):
                    return False
                if any(int(value) > 1000 for value in _COORD.findall(segment)):
                    return False
        pos = match.end()
        if pos == len(text):
            return True
        separator = _SEPARATOR.match(text, pos)
        if not separator:
            return False
        pos = separator.end()
    return False


def inverse_boxes(boxes, width, height):
    """Map boxes from a 90-degree clockwise rotation back to the original image."""
    if width <= 0 or height <= 0:
        raise ValueError("Invalid source dimensions")
    return {label: [[y0, height - x1, y1, height - x0] for x0, y0, x1, y1 in items]
            for label, items in boxes.items()}


def self_check():
    ship = "<ref>ship</ref><box>"
    first = "<5><7><9><12>"
    prefix = ship + ",".join([first] * 3)
    text = prefix + ",<0><0><1000><1000></box>"
    hit = trigger(text)
    assert hit["reason"] == "repeat3" and text[:hit["end"]] == prefix
    assert trigger(prefix[:-1]) is None
    assert trigger(ship + first + "," + first + "</box>, <ref>boat</ref><box>" + first + "</box>") is None
    bad = ship + "<5><5><5><6>,<9><7><8><8>,<0><5><6><5>"
    assert trigger(bad)["reason"] == "invalid3"
    dense = ship + ",".join(f"<{i}><2><{i + 1}><3>" for i in range(317)) + "</box>"
    assert valid_response(dense) and trigger(dense) is None
    assert valid_response(text) and valid_response(ship + "none</box>")
    assert not any(valid_response(t) for t in ("", prefix, ship + "</box>", text + ",", text + "</box>"))
    for raw in (text, bad, dense, ship + "none</box>"):
        expected = trigger(raw)
        for size in (1, 2, 7, 31):
            scanner = _Scanner()
            for start in range(0, len(raw), size):
                found = scanner.feed(raw[start:start + size])
                if found:
                    break
            assert found == expected
    assert inverse_boxes({"ship": [[10, 30, 80, 190]]}, 320, 100) == {"ship": [[30, 20, 190, 90]]}


if __name__ == "__main__":
    self_check()
    print("PASS")
