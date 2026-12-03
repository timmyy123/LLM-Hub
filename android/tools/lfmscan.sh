cd ~/litert_spike/.venv/lib/python3.12/site-packages/litert_torch 2>/dev/null || exit
ls generative/examples | tr '\n' ' '; echo
grep -rl -i "lfm" --include=*.py . | head
pip_ver=$(ls -d ../litert_torch-*.dist-info); echo $pip_ver
grep -rn -i "npu\|aot\|dispatch" generative/utilities/converter.py 2>/dev/null | head -5
