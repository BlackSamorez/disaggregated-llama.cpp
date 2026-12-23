#!/usr/bin/env python3
"""Measure localhost TTFT to the first token-bearing SSE event on Linux."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server', type=Path)
    parser.add_argument('decoder', type=Path)
    parser.add_argument('prefiller', type=Path)
    parser.add_argument('mode', choices=['base', 'ram', 'ssd'])
    parser.add_argument('--carve-out', action='store_true')
    parser.add_argument('--lengths', nargs='+', type=int, default=[128, 256, 512, 1024, 2048, 4096, 8192, 16384])
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--cold', type=int, default=0, help='evict only this private SSD test file before each cold run')
    parser.add_argument('--prefix', default='bench')
    args = parser.parse_args()
    if args.cold and args.mode != 'ssd':
        parser.error('--cold applies only to ssd')
    if not all(0 < n <= 16894 for n in args.lengths) or args.repeats < 1 or args.cold < 0:
        parser.error('Invalid prompt length or repetition count')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = str(sock.getsockname()[1])
    url = 'http://127.0.0.1:' + port
    cmd = [str(args.server.resolve()), '-m', str(args.decoder), '-sm', 'none', '-ngl', 'all',
           '-np', '1', '-c', '16896', '-b', '8192', '-ub', '8192', '-fa', 'on',
           '-ctxcp', '0', '-cram', '0', '--fit', 'on', '--no-warmup', '-t', '6', '-tb', '6',
           '--no-webui', '--host', '127.0.0.1', '--port', port, '-lv', '4']
    if args.mode != 'base':
        cmd += ['--prefiller', str(args.prefiller), '--prefiller-storage', args.mode]
        if args.carve_out:
            cmd += ['--prefiller-carve-out']
    name = args.prefix + '-' + args.mode
    with open(name + '.log', 'w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=log)
        try:
            for _ in range(1200):
                if proc.poll() is not None:
                    raise RuntimeError(f'Server exited. See {name}.log')
                try:
                    with urllib.request.urlopen(url + '/health', timeout=2) as health:
                        if health.status == 200:
                            break
                except OSError:
                    time.sleep(.1)
            else:
                raise TimeoutError('Server startup')

            def read_bytes():
                with open(f'/proc/{proc.pid}/io') as io:
                    return int(dict(line.split(':') for line in io)['read_bytes'])

            sentence = 'The bridge over the river was painted blue. The road follows the river through a green valley. '
            body = json.dumps({'content': sentence * 1100, 'add_special': True}).encode()
            with urllib.request.urlopen(url + '/tokenize', body) as response:
                tokens = json.load(response)['tokens']

            def request(length, phase, index):
                body = json.dumps(dict(prompt=tokens[:length], temperature=0, n_predict=2, seed=123,
                                       cache_prompt=False, stream=True, return_tokens=True)).encode()
                if phase == 'cold':
                    with args.prefiller.open('rb') as file:
                        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                before = read_bytes()
                arrival, ids = [], []
                times = None
                start = time.perf_counter_ns()
                with urllib.request.urlopen(url + '/completion', body, timeout=180) as response:
                    for line in response:
                        if not line.startswith(b'data: ') or line.startswith(b'data: [DONE]'):
                            continue
                        chunk = json.loads(line[6:])
                        if chunk.get('tokens'):
                            arrival.append((time.perf_counter_ns() - start) / 1e6)
                            ids.extend(chunk['tokens'])
                        if chunk.get('stop'):
                            times = chunk['timings']
                if not arrival or not times or times['prompt_n'] != length or times.get('cache_n'):
                    raise RuntimeError(f'Incomplete or cached request with {length} tokens, got {ids} and {times}')
                result = dict(mode=args.mode, phase=phase, index=index, n=length, ttft_ms=arrival[0],
                              second_ms=arrival[1] if len(arrival) > 1 else None, ids=ids,
                              prompt_ms=times['prompt_ms'], read_bytes=read_bytes() - before)
                sys.stdout.write(json.dumps(result) + '\n')
                sys.stdout.flush()

            for length in args.lengths:
                request(length, 'warmup', 0)
                for i in range(args.repeats):
                    request(length, 'warm', i)
                if args.mode == 'ssd':
                    for i in range(args.cold):
                        request(length, 'cold', i)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == '__main__':
    main()
