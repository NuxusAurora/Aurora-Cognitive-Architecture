"""Lossless targets for the coordinate network. No persisted dictionary or examples."""
import zlib


POSITIVE, NEGATIVE, END = 256, 257, 258
MAX_SYMBOLS = 4096
MAX_EXPANDED = 8 * MAX_SYMBOLS


def payload(values):
    # FF and FE never appear in valid UTF-8. One marker preserves polarity and order.
    data = bytearray()
    for value, positive in values:
        raw = value.encode("utf-8")
        if len(raw) + 2 > MAX_SYMBOLS or not value.strip():
            raise ValueError(f"单条记忆不能为空，内容最多 {MAX_SYMBOLS - 2} 个 UTF-8 字节。")
        data.append(255 if positive else 254)
        data.extend(raw)
    return data


def encode(data, dense):
    """Legacy targets start with a sign or END. Compressed targets start with a byte."""
    if dense and len(data) >= 64:
        packed = zlib.compress(data)
        if len(packed) < len(data):
            return [*packed, END]
    symbols = [POSITIVE if b == 255 else NEGATIVE if b == 254 else b for b in data]
    symbols.append(END)
    return symbols


def decode(symbols, dense):
    if not symbols or symbols[-1] != END or len(symbols) > MAX_SYMBOLS:
        return None
    try:
        if symbols[0] < 256:
            if not dense:
                return None
            reader = zlib.decompressobj()
            raw = reader.decompress(bytes(symbols[:-1]), MAX_EXPANDED + 1)
            if (not reader.eof or reader.unused_data or reader.unconsumed_tail
                    or not raw or len(raw) > MAX_EXPANDED):
                return None
        else:
            # Raw FF/FE predictions are invalid UTF-8, never polarity markers.
            if 254 in symbols or 255 in symbols:
                return None
            raw = bytes(255 if b == POSITIVE else 254 if b == NEGATIVE else b for b in symbols[:-1])
        values = []
        start = 0
        for end in range(1, len(raw) + 1):
            if end == len(raw) or raw[end] in (254, 255):
                if raw[start] not in (254, 255) or end - start >= MAX_SYMBOLS:
                    return None
                value = raw[start + 1:end].decode("utf-8")
                if not value.strip():
                    return None
                values.append((value, raw[start] == 255))
                start = end
        return values
    except (ValueError, zlib.error):
        return None
