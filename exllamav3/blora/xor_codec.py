"""Variable-length integers and explicit packed XOR runs."""

# A noncanonical encoding of zero cannot begin a legacy XOR stream.
PACKED_XOR = b"\x80\x00"


def read_uint(data, offset, bits=64):
    if offset == len(data):
        raise ValueError("Invalid unsigned LEB128 integer")
    first = data[offset]
    offset += 1
    if first < 128:
        return first, offset
    value = first & 127
    for shift in range(7, bits, 7):
        if offset == len(data):
            break
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            if not byte or value >= 1 << bits:
                break
            return value, offset
    raise ValueError("Invalid unsigned LEB128 integer")


def put_uint(out, value):
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)


def write_packed_run(out, start, data, previous_end):
    token = (start - previous_end) << 4
    length = len(data)
    if length == 1 and data[0].bit_count() == 1:
        put_uint(out, token | (data[0].bit_length() - 1))
    elif length == 1:
        put_uint(out, token | 8)
        out.extend(data)
    else:
        put_uint(out, token | 9)
        put_uint(out, length)
        out.extend(data)


def pack_explicit_runs(runs):
    out = bytearray(PACKED_XOR)
    previous_end = 0
    for start, data in runs:
        write_packed_run(out, start, data, previous_end)
        previous_end = start + len(data)
    return bytes(out) if previous_end else b""


def packed_spans(data, size, base=0, position=len(PACKED_XOR)):
    """Yield the tensor offset, payload position, length, and optional bit index."""
    if len(data) == len(PACKED_XOR):
        raise ValueError("Invalid packed XOR run")
    end = base
    while position < len(data):
        token, position = read_uint(data, position, bits=68)
        start = end + (token >> 4)
        tag = token & 15
        if tag < 8:
            end = start + 1
            if end > size:
                raise ValueError("Invalid packed XOR run")
            yield start, position, 1, tag
            continue
        length = 1
        if tag == 9:
            length, position = read_uint(data, position)
            if length < 2:
                raise ValueError("Invalid packed XOR run")
        elif tag > 9:
            raise ValueError("Invalid packed XOR run")
        end = start + length
        stop = position + length
        if end > size or stop > len(data) or not data[position] or not data[stop - 1]:
            raise ValueError("Invalid packed XOR run")
        yield start, position, length, -1
        position = stop
