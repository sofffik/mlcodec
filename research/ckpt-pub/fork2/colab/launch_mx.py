import subprocess
cmd = ("mkdir -p /content/mlpkg && tar -xzf /content/mlcodec_src.tgz -C /content/mlpkg && (cd /content/mlpkg && python build_lib.py > /content/mlbuild.log 2>&1); "
       "for sd in 11 12; do SEEDS=$sd VARIANTS=T16mx,T12mx EXPS=scratch TAG=_mx FIXED_STEPS=800 DUMP_M=/content/m_T16mx.npy DUMP_VARIANT=T16mx python /content/lossy_gpu6.py /content/out 300 0; done; "
       "python /content/m_size.py /content/m_T16mx.npy > /content/out/m_size.txt 2>&1; echo mx_done >> /content/jobs/done_side.txt")
subprocess.Popen("nohup bash -c '" + cmd + "' > /content/jobs/mx.log 2>&1 &", shell=True, cwd="/content"); print("started")
