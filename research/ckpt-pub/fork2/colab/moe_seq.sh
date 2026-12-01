#!/usr/bin/env bash
cd /content
DATA=wiki SEEDS=12 STEPS=600 python /content/moe_scratch.py /content/moe_out
DATA=edu SEEDS=11 STEPS=600 python /content/moe_scratch.py /content/moe_out
DATA=edu SEEDS=12 STEPS=600 python /content/moe_scratch.py /content/moe_out
echo moe_all_done >> /content/jobs/done_side.txt
