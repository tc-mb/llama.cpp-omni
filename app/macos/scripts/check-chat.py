"""Offline O5 ChatML probes. No active call, microphone, or second model."""

import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path


def solid_png(path, rgb):
    def chunk(kind, payload):
        return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', zlib.crc32(kind + payload))

    header = struct.pack('>IIBBBBB', 384, 384, 8, 2, 0, 0, 0)
    pixels = (b'\0' + bytes(rgb) * 384) * 384
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b''))


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: python3 check-chat.py MODEL_DIRECTORY (run build-xcframework.sh first)')
    root = Path(sys.argv[1]).resolve()
    build_root = Path(__file__).resolve().parents[1] / 'build'
    build = next(
        (p for p in (build_root / 'native-ninja', build_root / 'native-make', build_root / 'native')
         if (p / 'CMakeCache.txt').is_file()),
        None,
    )
    if build is None:
        sys.exit('Run app/macos/scripts/build-xcframework.sh first to configure build/native-{ninja,make}.')
    llm = next(iter(sorted(root.glob('*.gguf'))), root / 'MiniCPM-o-5-Q3mix-p45-LES.gguf')
    vision = next(iter(sorted((root / 'vision').glob('*.gguf'))), root / 'vision/MiniCPM-o-5-vision-F16.gguf')
    if not llm.is_file() or not vision.is_file():
        sys.exit('Expected the O5 LES model and its vision tower.')
    subprocess.run(['cmake', '--build', build, '--target', 'llama-completion', 'llama-mtmd-cli', '--parallel', '5'], check=True)

    def check(program, expected, *args):
        command = [build / 'bin' / program, *args, '-m', llm, '--moe-slot-bank', '256', '-c', '2048',
                   '-ngl', '99', '-ub', '128', '--temp', '0', '-n', '60', '--offline', '--no-warmup']
        output = subprocess.check_output(command, stdin=subprocess.DEVNULL, text=True, timeout=120)
        answer = output.split('</think>')[-1].split('[end of text]')[0].strip().rstrip('。.')
        if answer != expected:
            sys.exit(f'{program}: expected {expected}, got {answer!r}')
        print(f'check: {program} answered {answer}', flush=True)

    prompt = '<|im_start|>user\n17加26等于多少？只回答数字。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    check('llama-completion', '43', '--no-display-prompt', '-no-cnv', '-p', prompt)
    with tempfile.TemporaryDirectory() as folder:
        image = Path(folder) / 'sample.png'
        for color, rgb in [('红色', (240, 5, 5)), ('蓝色', (5, 5, 240))]:
            solid_png(image, rgb)
            check('llama-mtmd-cli', color, '--chat-template', 'chatml', '--mmproj', vision,
                  '--image', image, '-p', '这张图片的主色是什么？只说颜色。')


if __name__ == '__main__':
    main()
