a=$(cat /sys/class/net/eth2/statistics/tx_bytes); sleep 20; b=$(cat /sys/class/net/eth2/statistics/tx_bytes)
echo "upload MB/s: $(( (b-a)/20/1000000 ))"
cd ~/ltxlitert/hf_upload/.cache/huggingface/upload; n=0; u=0; for f in $(find . -name '*.metadata'); do n=$((n+1)); [ "$(sed -n 3p $f)" = "1" ] && u=$((u+1)); done; echo "uploaded $u of $n"
