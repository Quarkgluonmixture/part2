#!/usr/bin/env bash
# 左上面板：GPU + 内存 + 训练进程
GPUSTAT="/home/jiaming/.conda/envs/affecting/bin/gpustat"
while true; do
    clear
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━ GPU ━━━━━━━━━━━━━━━━━━━━━━━━━━"
    ${GPUSTAT} --color --gpuname-width 20 -u 2>/dev/null
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━ 系统内存 ━━━━━━━━━━━━━━━━━━━━━━━━"
    free -h
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━ 训练进程 ━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "USER       PID   %CPU  %MEM  RSS     ELAPSED  CMD"
    ps -eo user,pid,pcpu,pmem,rss,etime,cmd --sort=-%cpu \
        | grep "main\.py" | grep -v grep \
        | awk '{printf "%-10s %-6s %5s%% %5s%% %6sMB  %8s  %s\n", $1,$2,$3,$4,int($5/1024),$6,$7}' \
        | head -5
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━ CPU ━━━━━━━━━━━━━━━━━━━━━━━━━━"
    uptime
    sleep 3
done
