for f in /tmp/tmpqeabj2id.error /tmp/tmp8oo9qz7u.error; do
  echo "=== $f"
  grep -v "memory_map\|gnu_build_id\|accelerator_registry\|gpu_registry\|cpu_registry\|environment.cc\|outstream" "$f" | grep -i -E "error|fail|unsupport|exceed|limit|memory|partition|op " | head -15 | cut -c1-300
done
