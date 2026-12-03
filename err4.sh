f=/tmp/tmp8oo9qz7u.error
grep -v "ForceFormat" "$f" | grep -i -E "error|fail|abort|segfault|signal|killed|exceed|out of memory|vtcm|spill" | head -12 | cut -c1-300
echo "--- tail"; tail -5 "$f" | cut -c1-300
