#!/usr/bin/env bash
# Wait until the three background tasks (CUDA build, Limiter step5, step6) all report rc= in their outputs.
T=/tmp/claude-1000/-home-mpr7366-software-AgenticTest/846b85af-cc97-42a6-b18a-b32d27e99864/tasks
until grep -q "^rc=" "$T/bmbadjalq.output" 2>/dev/null && \
      grep -q "^rc=" "$T/bi0mo5omn.output" 2>/dev/null && \
      grep -q "^rc=" "$T/bhmwjzw03.output" 2>/dev/null; do sleep 5; done
echo ALL-THREE-DONE
