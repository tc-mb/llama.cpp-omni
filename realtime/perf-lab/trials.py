"""One backend at a time on the local gateway. Defaults to the deployed GGUF."""
import os
import sys
from compare import here, test

common = ['PRUNED_NGL=41','PRUNED_CPU_MOE=19','PRUNED_LOCAL_OPS=1','PRUNED_FC=1',
          'PRUNED_TMPFS='+os.environ.get('PRUNED_TMPFS','0')]
opts = {
    'stock': [],
    'graph': ['PRUNED_CUDA=graph','CPM_CUDA_GRAPHS=64','CPM_GRAPH_TRACE=1'],
    'glue': ['PRUNED_GLUE=1','GGML_MINICPM_ASYNC=1','GGML_MINICPM_REDUCE=1','GGML_MINICPM_GLUE_TRACE=1'],
    'fuse': ['GGML_MINICPM_FUSE=1'],
    'topk': ['GGML_CUDA_MINICPM_TOPK=1'],
    'cutlass': ['PRUNED_CUDA=cutlass','CPM_CUDA_GRAPHS=64','CPM_GRAPH_TRACE=1'],
}
if __name__ == '__main__':
    for spec in sys.argv[1:]:
        label, *keys = spec.split(':')
        flags = common.copy()
        for key in keys:
            if key in ('stream', 'fast', 'trace', 'budget', 'av'):
                continue
            if '=' in key:
                flags.append(key)
            else:
                flags.extend(opts[key])
        cases = None
        if 'fast' in keys:
            cases = [('', ['-n','3'])]
        if 'stream' in keys:
            cases = [('', ['-n','3']), ('fps',['-n','1','--stream','--tail','6']),
                     ('desk',['-n','1','--policy',here/'fc/desktop-policy.json','--latency',
                        '--omit-tts','--silent','3','--tail','7','--stream'])]
        if 'av' in keys:
            cases = [('fps',['-n','2','--stream','--tail','6'])]
        if 'budget' in keys:
            cases = (cases or []) + [('budget',['-n','2','--stream','--tail','6','--ns-budgets','12','6'])]
        test(label, *flags, cases=cases, trace='trace' in keys)
