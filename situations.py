"""Reproducible split-specific scenario assembly and prompt generation."""
from collections import Counter
from functools import lru_cache
import hashlib
import random

from protocols import DOM, KEYS, ROOT, manual, read, uid, write

# Entries are (intent count, column offset, phrasings, subject pool, renderers).
SPLITS = {
'mine': (16, 2, 2, '林场 影城 花店 船队 矿山 粮仓 书店 极地馆'.split(), [
    '交班：{name}上次是“{old}”。今天{time}这单是{new}。',
    '本次{name}工单（{time}）：{new}。另附已结案旧单：{old}。',
    '{time}同事补充：{old}是{name}旧记录。这次{new}。',
    '同事转述{name}的最新情况：{new}。至于“{old}”，那是{time}前的旧工单。']),
'gate': (12, 4, 2, '机修 零售 仓配 海运 展会 代工 采购 校务'.split(), [
    '{name}巡检｜归档项：{old}；{time}在办项：{new}。',
    '核查{name}单据，{time}当前结论：{new}。已失效批注：{old}。',
    '{name}工单{time}复核：原记录“{old}”作废，以“{new}”为准。',
    '审计快照 {time}，{name}现状：{new}。此前“{old}”属于另一批次。']),
'test': (28, 6, 4, '咖啡馆 材料厂 渔场 车队 民宿 乐团 餐厅 游乐园'.split(), [
    '我在{name}。昨天那单是{old}，现在{time}我处理的是另一单，{new}。',
    '说说{name}的事，我这会儿{new}。别把旧备注“{old}”算进来，{time}前就过时了。',
    '同事说“{old}”，那是上回。我的{name}新单是{time}来的，{new}。',
    '{name}这单{time}刚更新，{new}。你可能还记得“{old}”，那件事早处理完了。',
    '关于{name}，{time}前发的那条“{old}”我撤回了。这回准确的情况是{new}。',
    '我想处理{name}刚才那件事，{new}。{time}前那次才是{old}。',
    '我这有两条{name}的消息。前一条说“{old}”后来撤了，{time}那条说“{new}”才算数。',
    '{time}我接手{name}这单时，{new}。之前你看到的“{old}”说的是别人的事。'])}


@lru_cache(None)
def cases(d, split):
    count, start, n, names, forms = SPLITS[split]
    rng = random.Random(f'harness.v3|{d}|{split}')
    result = []
    for label in range(8):
        # Rotate correct positions over all intents, independently shuffle distractors.
        positions = [(label+j)%8 for j in range(count)]
        rng.shuffle(positions)
        schedule = [i%len(forms) for i in range(count)]
        rng.shuffle(schedule)
        decoys = [i for i in range(8) if i != label]
        rng.shuffle(decoys)
        for j in range(count):
            decoy = decoys[j%7]
            order = [i for i in range(8) if i != label]
            rng.shuffle(order)
            order.insert(positions[j], label)
            data = dict(name=rng.choice(names), time=f'{rng.randrange(8,21)}:{rng.randrange(60):02d}',
                        new=DOM[d][label][start+j%n], old=DOM[d][decoy][start+rng.randrange(n)])
            scene = forms[schedule[j]].format(**data)
            result.append(dict(id=uid(f'{d}/{scene}'),domain=d,split=split,scene=scene,
                intent=label,decoy=decoy,order=order,form=schedule[j],phrase=j%n))
    rng.shuffle(result)
    assert set(Counter(r['order'].index(r['intent']) for r in result).values()) == {count}
    return result


def prompt(d, rule, r):
    options = ' '.join(f'{k}.{DOM[d][a][0]}' for k,a in zip(KEYS, r['order']))
    header = f'手册：\n{rule}\n' if rule else ''
    return f'{header}情境：{r["scene"]}\n现在应执行哪一个动作？\n{options}\n只答字母。'


def freeze():
    rows = [r for d in DOM for split in SPLITS for r in cases(d, split)]
    assert len({r['scene'] for r in rows}) == len({r['id'] for r in rows}) == len(rows) == 2240
    paths = {ROOT/'data'/'cases.json':rows,
             ROOT/'data'/'initial.json':{d:manual(d) for d in DOM}}
    for fp, data in paths.items():
        if fp.exists() and read(fp) != data:
            raise ValueError(f'Frozen data changed. Refusing to overwrite {fp}.')
        if not fp.exists():
            write(fp, data)
    return {str(fp.relative_to(ROOT).as_posix()):hashlib.sha256(fp.read_bytes()).hexdigest() for fp in paths}


if __name__=='__main__':
    print(freeze())
