#!/usr/bin/env python3
"""GNM Face Tracker relay: browser (WebSocket) -> OSC and/or JSON over UDP.

The GNM Face Tracker web page can't send UDP itself, so it streams its
tracking data to this small program, which forwards it to other apps.

Run:   python3 gnm_relay.py
Then in the web page tick "Send to apps".

Default output is OSC to 127.0.0.1:8338 (FaceOSC's port), so apps and
patches made for FaceOSC work as they are. Messages sent every frame:

  FaceOSC-compatible (approximate ranges, derived from GNM blendshapes):
    /found                  i     1 = face tracked, 0 = lost
    /pose/position          f f   face centre in video pixels
    /pose/scale             f     face size (about 1 at arm's length)
    /pose/orientation       f f f pitch, yaw, roll in radians
    /gesture/mouth/width    f     ~ 12 .. 18
    /gesture/mouth/height   f     ~ 1 .. 7
    /gesture/eyebrow/left   f     ~ 7 .. 9
    /gesture/eyebrow/right  f     ~ 7 .. 9
    /gesture/eye/left       f     ~ 2.5 .. 3.5 (lower = closed)
    /gesture/eye/right      f     ~ 2.5 .. 3.5
    /gesture/jaw            f     ~ 20 .. 26
    /gesture/nostrils       f     ~ 5 .. 7
  GNM extras:
    /gnm/pose               f f f yaw, pitch, roll in degrees
    /gnm/position           f f f head position in metres (camera space)
    /gnm/blendshapes        68 f  all OpenXR blendshapes, 0..1, in the order
                                  of /gnm/names (sent once a second)
    /gnm/names              68 s  the blendshape names
    /gnm/blendshape/<name>  f     one message per blendshape, 0..1

Options:
  --osc HOST:PORT    OSC target (default 127.0.0.1:8338). Repeatable.
  --no-osc           Don't send OSC.
  --udp HOST:PORT    Also send the raw JSON as UDP (same format as the Python
                     gnm_webcam.py --udp). Repeatable.
  --ws-port N        WebSocket port the web page connects to (default 9980).
  --quiet            Don't print the live status line.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import math
import socket
import struct
import sys
import time

# --------------------------------------------------------------------------
# OSC encoding (no dependencies)
# --------------------------------------------------------------------------

def _osc_str(s: str) -> bytes:
  b = s.encode() + b'\0'
  return b + b'\0' * (-len(b) % 4)


def osc_message(address: str, *args) -> bytes:
  tags, data = ',', b''
  for a in args:
    if isinstance(a, bool):
      tags += 'T' if a else 'F'
    elif isinstance(a, int):
      tags += 'i'; data += struct.pack('>i', a)
    elif isinstance(a, float):
      tags += 'f'; data += struct.pack('>f', a)
    else:
      tags += 's'; data += _osc_str(str(a))
  return _osc_str(address) + _osc_str(tags) + data


def osc_bundle(messages: list[bytes]) -> bytes:
  out = _osc_str('#bundle') + struct.pack('>Q', 1)  # 1 = "immediately"
  for m in messages:
    out += struct.pack('>i', len(m)) + m
  return out


# --------------------------------------------------------------------------
# Frame -> OSC messages
# --------------------------------------------------------------------------

def _lerp(a, b, t):
  return a + (b - a) * max(0.0, min(1.0, t))


def faceosc_messages(frame: dict) -> list[bytes]:
  if not frame.get('found'):
    return [osc_message('/found', 0)]
  bs = frame.get('blendshapes') or {}
  g = lambda k: float(bs.get(k, 0.0))
  face = frame.get('face') or {}
  msgs = [osc_message('/found', 1)]
  if face:
    msgs.append(osc_message('/pose/position', float(face.get('x', 0)), float(face.get('y', 0))))
    msgs.append(osc_message('/pose/scale', float(face.get('scale', 1))))
  d2r = math.pi / 180
  msgs.append(osc_message('/pose/orientation', float(frame['pitch']) * d2r,
                          float(frame['yaw']) * d2r, float(frame['roll']) * d2r))
  if bs:
    smile = (g('lip_corner_puller_l') + g('lip_corner_puller_r')) / 2
    stretch = (g('lip_stretcher_l') + g('lip_stretcher_r')) / 2
    pucker = (g('lip_pucker_l') + g('lip_pucker_r')) / 2
    jaw = g('jaw_drop')
    mouth_open = min(1.0, jaw + 0.3 * (g('lower_lip_depressor_l') + g('lower_lip_depressor_r')) / 2)
    brow_l = (g('inner_brow_raiser_l') + g('outer_brow_raiser_l')) / 2 - g('brow_lowerer_l')
    brow_r = (g('inner_brow_raiser_r') + g('outer_brow_raiser_r')) / 2 - g('brow_lowerer_r')
    eye_l = g('eyes_closed_l'); eye_r = g('eyes_closed_r')
    msgs += [
        osc_message('/gesture/mouth/width', _lerp(14.0, 18.0, smile + stretch) - 2.0 * pucker),
        osc_message('/gesture/mouth/height', _lerp(1.0, 7.0, mouth_open)),
        osc_message('/gesture/eyebrow/left', _lerp(7.5, 9.0, 0.5 + brow_l / 2)),
        osc_message('/gesture/eyebrow/right', _lerp(7.5, 9.0, 0.5 + brow_r / 2)),
        osc_message('/gesture/eye/left', _lerp(3.4, 2.4, eye_l)),
        osc_message('/gesture/eye/right', _lerp(3.4, 2.4, eye_r)),
        osc_message('/gesture/jaw', _lerp(20.0, 26.0, jaw)),
        osc_message('/gesture/nostrils', _lerp(5.0, 7.0, (g('nose_wrinkler_l') + g('nose_wrinkler_r')) / 2)),
    ]
  return msgs


class Outputs:
  def __init__(self, osc_targets, udp_targets):
    self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self.osc = osc_targets
    self.udp = udp_targets
    self.last_names = 0.0

  def send(self, raw: str, frame: dict):
    for addr in self.udp:
      try: self.sock.sendto(raw.encode(), addr)
      except OSError: pass
    if not self.osc:
      return
    msgs = faceosc_messages(frame)
    if frame.get('found'):
      msgs.append(osc_message('/gnm/pose', float(frame['yaw']), float(frame['pitch']), float(frame['roll'])))
      if frame.get('tvec'):
        msgs.append(osc_message('/gnm/position', *[float(v) for v in frame['tvec']]))
      bs = frame.get('blendshapes')
      if bs:
        names = list(bs.keys())
        if time.time() - self.last_names > 1.0:
          msgs.append(osc_message('/gnm/names', *names)); self.last_names = time.time()
        msgs.append(osc_message('/gnm/blendshapes', *[float(bs[n]) for n in names]))
        msgs += [osc_message(f'/gnm/blendshape/{n}', float(bs[n])) for n in names]
    # Send as individual messages (most receivers, incl. FaceOSC clients,
    # handle these more reliably than large bundles).
    for addr in self.osc:
      for m in msgs:
        try: self.sock.sendto(m, addr)
        except OSError: pass


# --------------------------------------------------------------------------
# Minimal WebSocket server (RFC 6455, text frames only)
# --------------------------------------------------------------------------

GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'


async def ws_handshake(reader, writer) -> bool:
  request = await reader.readuntil(b'\r\n\r\n')
  headers = {}
  for line in request.decode('latin1').split('\r\n')[1:]:
    if ':' in line:
      k, v = line.split(':', 1)
      headers[k.strip().lower()] = v.strip()
  key = headers.get('sec-websocket-key')
  if not key or 'websocket' not in headers.get('upgrade', '').lower():
    writer.write(b'HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n')
    await writer.drain()
    return False
  accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
  writer.write(('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n'
                'Connection: Upgrade\r\n'
                f'Sec-WebSocket-Accept: {accept}\r\n\r\n').encode())
  await writer.drain()
  return True


async def ws_frames(reader, writer):
  buf = b''
  while True:
    head = await reader.readexactly(2)
    fin, op = head[0] & 0x80, head[0] & 0x0F
    masked, n = head[1] & 0x80, head[1] & 0x7F
    if n == 126: n = struct.unpack('>H', await reader.readexactly(2))[0]
    elif n == 127: n = struct.unpack('>Q', await reader.readexactly(8))[0]
    mask = await reader.readexactly(4) if masked else b'\0\0\0\0'
    data = bytearray(await reader.readexactly(n))
    for i in range(n):
      data[i] ^= mask[i % 4]
    if op == 0x8:   # close
      writer.write(b'\x88\x00'); await writer.drain(); return
    if op == 0x9:   # ping -> pong
      writer.write(bytes([0x8A, len(data)]) + bytes(data)); await writer.drain(); continue
    if op in (0x1, 0x0):
      buf += bytes(data)
      if fin:
        yield buf.decode('utf-8', 'replace'); buf = b''


# --------------------------------------------------------------------------

def parse_target(s: str):
  host, port = s.rsplit(':', 1)
  return (host, int(port))


def main():
  p = argparse.ArgumentParser(description='GNM Face Tracker relay (WebSocket -> OSC / UDP).')
  p.add_argument('--osc', action='append', default=None, metavar='HOST:PORT')
  p.add_argument('--no-osc', action='store_true')
  p.add_argument('--udp', action='append', default=[], metavar='HOST:PORT')
  p.add_argument('--ws-port', type=int, default=9980)
  p.add_argument('--quiet', action='store_true')
  a = p.parse_args()
  osc = [] if a.no_osc else [parse_target(t) for t in (a.osc or ['127.0.0.1:8338'])]
  udp = [parse_target(t) for t in a.udp]
  out = Outputs(osc, udp)
  stats = {'n': 0, 't': time.time(), 'clients': 0}

  async def handle(reader, writer):
    peer = writer.get_extra_info('peername')
    try:
      if not await ws_handshake(reader, writer):
        return
      stats['clients'] += 1
      print(f'\nweb page connected ({peer[0]})', flush=True)
      async for raw in ws_frames(reader, writer):
        try:
          frame = json.loads(raw)
        except json.JSONDecodeError:
          continue
        out.send(raw, frame)
        stats['n'] += 1
        now = time.time()
        if not a.quiet and now - stats['t'] > 0.5:
          rate = stats['n'] / (now - stats['t'])
          if frame.get('found'):
            line = (f"\r{rate:5.1f} msg/s  yaw {frame['yaw']:+6.1f}  pitch {frame['pitch']:+6.1f}"
                    f"  roll {frame['roll']:+6.1f}  jaw {frame.get('blendshapes', {}).get('jaw_drop', 0):.2f}   ")
          else:
            line = f'\r{rate:5.1f} msg/s  no face' + ' ' * 40
          sys.stdout.write(line); sys.stdout.flush()
          stats['n'], stats['t'] = 0, now
    except (asyncio.IncompleteReadError, ConnectionError, asyncio.LimitOverrunError):
      pass
    finally:
      if stats['clients']:
        stats['clients'] -= 1
      print('\nweb page disconnected', flush=True)
      writer.close()

  async def serve():
    server = await asyncio.start_server(handle, '127.0.0.1', a.ws_port)
    print('GNM Face Tracker relay')
    print(f'  waiting for the web page on ws://localhost:{a.ws_port}')
    for h, pt in osc: print(f'  sending OSC to {h}:{pt}')
    for h, pt in udp: print(f'  sending JSON over UDP to {h}:{pt}')
    print('  press Ctrl+C to stop\n', flush=True)
    async with server:
      await server.serve_forever()

  try:
    asyncio.run(serve())
  except KeyboardInterrupt:
    print('\nstopped')
  except OSError as e:
    print(f'Could not listen on port {a.ws_port}: {e}\n'
          f'Is the relay already running? Or pick another port with --ws-port.')


if __name__ == '__main__':
  main()
