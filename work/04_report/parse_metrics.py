import json, re

path = r'C:/Users/WangZichao/.claude/projects/D--ProgramData-UESTC-Postgraduate-wangxinbei-AIComp/e5e7e6e6-c847-4df0-91a5-45b1da1775c2/tool-results/bffq4jy5z.txt'
content = open(path, encoding='utf-8').read()
parts = re.split(r'=== (block_\d+) ===', content)
for i in range(1, len(parts), 2):
    block_name = parts[i]
    raw = parts[i+1].strip()
    data = json.loads(raw)
    print('###', block_name)
    for config in ['legacy', 'cpi', 'cpi+geo', 'cpi+geo+assoc']:
        if config in data:
            m = data[config]
            print("{:22s} local={:.4f}  fusion={:.4f}  assoc={:.4f}  class={:.4f}".format(
                config, m['local']['f1'], m['fusion']['f1'], m['association']['f1'], m['class']['macro_f1']))
    print()
