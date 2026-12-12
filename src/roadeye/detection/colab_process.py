"""Colab 셀이 중단된 뒤 학습 프로세스가 끝난 것을 확인한다."""

import subprocess


def run_logged(command, cwd, log):
    child = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    try:
        code = child.wait()
    except BaseException:
        child.terminate()
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        raise
    if code:
        raise subprocess.CalledProcessError(code, command)
