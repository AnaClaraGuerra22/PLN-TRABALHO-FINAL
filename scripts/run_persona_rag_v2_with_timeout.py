#!/usr/bin/env python3
"""Executa uma chamada do piloto V2 com prazo maximo e encerramento do processo filho.

Evitamos deixar o modelo local CPU bloqueado por horas. A V2 salva somente
respostas completas; quando o prazo expira a resposta parcial nao e aprovada.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Executar uma chamada do piloto V2 com timeout")
    parser.add_argument("--timeout-seconds", type=int, default=600)
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Comando e argumentos do piloto V2")
    parsed = parser.parse_args(argv)
    if parsed.timeout_seconds <= 0:
        parser.error("--timeout-seconds deve ser positivo")
    args = parsed.args
    if args and args[0] == "--":
        args = args[1:]
    if not args:
        parser.error("Informe comando do piloto, ex.: generate --max-new 1 --ack-automatic-only")
    script = Path(__file__).with_name("run_persona_rag_pilot_v2.py")
    if not script.is_file():
        parser.error(f"Script do piloto nao encontrado: {script}")
    cmd = [sys.executable, "-u", str(script), *args]
    print(f"Tempo maximo por execucao: {parsed.timeout_seconds} segundos", flush=True)
    try:
        return subprocess.run(cmd, timeout=parsed.timeout_seconds, check=False).returncode
    except subprocess.TimeoutExpired:
        print("LIMITE DE TEMPO ATINGIDO. Processo filho encerrado; respostas ja completas preservadas.", file=sys.stderr, flush=True)
        return 124

if __name__ == "__main__":
    sys.exit(main())
