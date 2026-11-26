from collections import defaultdict
from dataclasses import dataclass
from math import fsum
from statistics import median

from .analysis import calibrate, eligible, features, in_sample_pairs, residual, windowed


@dataclass(frozen=True, slots=True)
class BlindReading:
    grade: str
    element: str
    case: str
    week: int
    truth: float
    estimated: float
    naive: float
    support: int

    def evidence(self):
        return {"牌号":self.grade,"元素":self.element,"归档炉次":self.case,"回放日":self.week,
                "终检":self.truth,"估计终检":round(self.estimated,5),"基线终检":round(self.naive,5),"前缀样本":self.support}


@dataclass(frozen=True, slots=True)
class VersionTrial:
    grade: str
    element: str
    case: str
    week: int
    truth: float
    full_estimate: float
    near_estimate: float
    full_distance: float
    near_distance: float
    full_pairs: tuple
    near_pairs: tuple

    def evidence(self):
        return {"牌号":self.grade,"元素":self.element,"归档炉次":self.case,"回放日":self.week,
                "终检":self.truth,"原版估算":round(self.full_estimate,5),"近班估算":round(self.near_estimate,5),
                "原版绝对误差":round(abs(self.truth-self.full_estimate),5),"近班绝对误差":round(abs(self.truth-self.near_estimate),5)}


def held_sequences(archive, final_day):
    sequence=defaultdict(list)
    by_identifier=defaultdict(set)
    for sample in archive:
        if sample.closed and sample.heated < final_day and sample.published < final_day:
            by_identifier[sample.archive].add(sample)
    for rows in by_identifier.values():
        if len(rows)==1:
            selected=rows.pop()
            sequence[selected.grade,selected.element].append(selected)
    return sequence


def held_heat_paths(archive, *, first_day, final_day, allowance):
    sequence=held_sequences(archive,final_day)
    evidence=[]
    omitted=[]
    for (grade,element), rows in sorted(sequence.items()):
        by_heat=defaultdict(list)
        for r in rows:
            by_heat[r.heated].append(r)
        for day, held in sorted(by_heat.items()):
            if day<first_day:
                continue
            history=eligible(archive,day,grade=grade,element=element)
            if len(history)<7:
                omitted.append({"牌号":grade,"元素":element,"回放日":day,"状态":"训练期炉次过少"})
                continue
            estimator=calibrate(history,penalty=allowance)
            simple=median(row.after-row.before for row in history)
            for row in sorted(held,key=lambda record:record.archive):
                drift,_=residual(estimator,features(row.reclaim,row.mass,row.temp))
                evidence.append(BlindReading(grade,element,row.archive,day,row.after,row.before+drift,row.before+simple,len(history)))
    return evidence,omitted


def held_version_paths(archive, *, first_day, final_day, allowance, window, minimum=7):
    sequence=held_sequences(archive,final_day)
    trials=[]
    for (grade,element), rows in sorted(sequence.items()):
        by_heat=defaultdict(list)
        for r in rows:
            by_heat[r.heated].append(r)
        for day, held in sorted(by_heat.items()):
            if day<first_day:
                continue
            history=eligible(archive,day,grade=grade,element=element)
            recent=windowed(history,day,window=window)
            if len(history)<minimum or len(recent)<minimum:
                continue
            full_fit=calibrate(history,penalty=allowance)
            near_fit=calibrate(recent,penalty=allowance)
            full_pairs=in_sample_pairs(full_fit,history)
            near_pairs=in_sample_pairs(near_fit,recent)
            for row in sorted(held,key=lambda record:record.archive):
                full_drift,full_distance=residual(full_fit,features(row.reclaim,row.mass,row.temp))
                near_drift,near_distance=residual(near_fit,features(row.reclaim,row.mass,row.temp))
                trials.append(VersionTrial(grade,element,row.archive,day,row.after,row.before+full_drift,
                                           row.before+near_drift,full_distance,near_distance,full_pairs,near_pairs))
    return trials


def control_variance(samples):
    choices=defaultdict(list)
    for run in samples:
        choices[run.grade,run.element].append(run)
    measures=[]
    for (grade,element),rows in sorted(choices.items()):
        errors=[line.truth-line.estimated for line in rows]
        naive=[abs(line.truth-line.naive) for line in rows]
        signed=fsum(errors)/len(rows)
        mae=fsum(abs(x) for x in errors)/len(rows)
        base=fsum(naive)/len(rows)
        absolute=sorted(abs(x) for x in errors)
        detail={"牌号":grade,"元素":element,"回放炉次":len(rows),"平均偏差":round(signed,6),
                "残差平均绝对值":round(mae,6),"基线平均绝对值":round(base,6),"最大误差":round(absolute[-1],6),
                "中位绝对误差":round(median(absolute),6),"模型胜出炉次":sum(abs(x)<y for x,y in zip(errors,naive,strict=True))}
        detail["误差改善比例"]=round((base-mae)/base,4) if base else None
        measures.append(detail)
    return measures
