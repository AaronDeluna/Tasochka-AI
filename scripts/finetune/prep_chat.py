# sample dialogs from the chat parts of the corpus into JSONL for SFT
import re, json, random
random.seed(0)
TURN=re.compile(r"<(user|assistant)>\n(.*?)\n</\1>\n", re.S)
def dialogs(path, maxbytes):
    txt=open(path,encoding='utf-8',errors='ignore').read(maxbytes)
    for block in re.split(r"\n\n(?=<user>)", txt):
        t=[{'role':r,'content':c.strip()} for r,c in TURN.findall(block+"\n")]
        if len(t)>=2 and t[0]['role']=='user' and t[-1]['role']=='assistant' and all(x['content'] for x in t): yield t
for name,path,mb,k in [('saiga','/workspace/tasochka/datasets/mix/ru_chat/saiga_chat.txt',90,14000),('smoltalk','/workspace/tasochka/datasets/mix/en_chat/smoltalk_chat.txt',200,6000)]:
    d=[x for x in dialogs(path,mb*10**6) if sum(len(y['content']) for y in x)<12000]
    random.shuffle(d); d=d[:k]
    with open(f'/workspace/ft/sft_data/{name}.jsonl','w',encoding='utf-8') as f:
        for x in d: f.write(json.dumps({'messages':x},ensure_ascii=False)+'\n')
    print(name,len(d))
