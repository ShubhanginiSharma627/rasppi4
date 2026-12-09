
# mcp3208.py
# Library implementation to support mcp3208 ADC operations

_spi = None

def build_command(channel):
    if not (0 <= channel <= 7):
        raise ValueError("Channel must be between 0 and 7")
    # MCP3208 protocol: start bit, single-ended/differential, channel selection D2, D1, D0
    # For single-ended: Start bit (1), SGL (1), D2
    # cmd[0] = 0x06 if channel < 4 else 0x07
    # cmd[1] = (channel & 0x03) << 6
    # cmd[2] = 0x00
    b0 = 0x06 if channel < 4 else 0x07
    b1 = (channel & 0x03) << 6
    return [b0, b1, 0x00]

def parse_response(response):
    # MCP3208 is a 12-bit ADC. Response contains 12 bits on the last two bytes.
    # Mask out leading bits to retrieve the 12-bit code.
    return ((response[1] & 0x0F) << 8) | response[2]

def code_to_volts(code, v_ref=3.3, k_div=1.0):
    return (code * v_ref / 4095.0) * k_div

def read_code(channel):
    if _spi is None:
        raise RuntimeError("SPI interface is not initialized")
    cmd = build_command(channel)
    res = _spi.xfer2(cmd)
    return parse_response(res)
