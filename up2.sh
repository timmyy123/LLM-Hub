cd ~/ltxlitert/hf_upload/.cache/huggingface/upload
up=0; com=0; n=0; for f in $(find . -name '*.metadata'); do n=$((n+1)); a=$(sed -n 5p $f); b=$(sed -n 6p $f); [ "$a" = "1" ] && up=$((up+1)); [ "$b" = "1" ] && com=$((com+1)); done
echo "files=$n uploaded=$up committed=$com"; head -6 $(find . -name '*.metadata' | head -1)
ip -s link | grep -A3 -E "^[0-9]+: (eth|wl|en)" | head -12
