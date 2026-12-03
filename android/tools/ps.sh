date +%H:%M
pgrep -af "ltx_comp|sana_pipe|sana_dl|ltx_chain|long_pipe|sana_pkg|compile_npu|convert_|ltxvae" | grep -v pgrep | cut -c1-160
