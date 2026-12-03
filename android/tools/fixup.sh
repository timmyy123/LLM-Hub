pkill -f ltx_upload2.sh; sleep 1; pkill -f "python -I -"; sleep 2
find ~/ltxlitert/npu ~/sana/npu -name "*.tflite" -size 0 -print -delete | sed 's|.*/npu/||'
cp /mnt/c/Users/timmy/package_probe.py ~/ltxlitert/tools/ltxv_litert/package_probe.py
cp /mnt/c/Users/timmy/sana_package_probe.py ~/sana/tools/sana_litert/package_probe.py 2>/dev/null
echo FIXUP_DONE
