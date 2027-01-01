# Wait for previous workload to drain. Keep the independent Windows check.
gpu_ready(){
    local f u n ok=0
    for ((n=0;n<45;n++));do
        read f u < <(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits|tr -d ,)
        if (( f>480 && u<40 ));then
            ok=$((ok+1))
            if ((ok>=2));then return 0;fi
        else ok=0;fi
        sleep .25
    done
    echo "busy or insufficient GPU headroom" >&2
    return 1
}
