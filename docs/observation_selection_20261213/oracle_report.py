"""Frame first, then scene-balanced summaries. No pooling across pixel masks."""
from collections import defaultdict
from statistics import mean
from oracle_core import P,PLUS,D,PO,QO,DO,NAMES


def summarize(rows,scenes):
    out=[]
    for table in ['reproduction','support','exact','full','pairs']:
        groups=defaultdict(list)
        for row in rows[table]:
            groups[row['method'],row['region'],row.get('lambda','')].append(row)
        for (method,region,lam),group in groups.items():
            scopes={s:[s] for s in scenes}
            if len(group)==13 and len(scenes)==5:
                scopes.update(equal_weight_5=scenes,frames_13=scenes)
                for s in scenes:
                    scopes['without_'+s]=[k for k in scenes if k!=s]
            skip={'method','scene','frame','region','lambda','order','start','status','left','right','left_start','right_start'}
            for name,subset in scopes.items():
                trial=[r for r in group if r['scene'] in subset]
                for metric in sorted(set.union(*(set(r) for r in trial))-skip):
                    buckets=defaultdict(list)
                    for r in trial:
                        if r.get(metric) is not None:
                            buckets[r['scene']].append(float(r[metric]))
                    vals=sum(buckets.values(),[])
                    values=vals if name=='frames_13' else [mean(b) for b in buckets.values()]
                    value=mean(values) if values and (name=='frames_13' or len(buckets)==len(subset)) else None
                    row=dict(table=table,method=method,region=region,scope=name,metric=metric,
                             n=len(vals),valid_scenes=len(buckets),mean=value,
                             negative=sum(x< -1e-10 for x in vals),tie=sum(abs(x)<=1e-10 for x in vals),
                             positive=sum(x>1e-10 for x in vals))
                    row['lambda']=lam
                    out.append(row)
    return out


def fmt(x):
    return '—' if x is None else f'{x:.5f}'


def report(root,rows,log,check):
    lines=['# 실험 8 · 관측 선택의 개선 여지',f"`{root.name}` · 기준 커밋 `{log['commit']}`"]
    if rows.get('synthetic'):
        tests=check['exhaustive']
        gap=max(r['gap_sum3'] for r in rows['synthetic'] if 'gap_sum3' in r)
        lines+=['## 8A · 합성 검산',
                '| 조건 | P | D | P+-Oracle | D-Oracle |\n|---|---:|---:|---:|---:|\n'
                '| 동일 관측 | 0 | 0 | 0 | 0 |\n| 좌우 분리 | 16 | 16 | 16 | 0 |\n'
                '| 순위 오류 | 32 | 32 | 0 | 0 |\n| 좌우를 한 셀로 병합 | 16 | 16 | 16 | 16 |',
                '![벽 비교](wall.png)',
                f"{len(tests)}개 장면에서 부모와 셀별 조합을 전수 검사했다. M의 최소 RGB 절대차 합과 8B가 일치했다. 8C의 모든 시험 행동과 초기 상태에서 전체 재렌더링을 {sum(v['full_trial_checks'] for v in tests.values())}회 대조했다. 전수 최저값 대비 최대 격차는 RGB 정수 합 기준 {gap}이다. 작은 장면에서의 일치로 실사진의 전역 최적성을 보장할 수 없다.",
                '단일 셀은 좌우를 함께 선택한다. 기준 관측이 가려진 경우, 어려운 픽셀을 비우는 경우, 앞 셀 교체에 따른 뒤 셀 노출, 정밀도와 동점, 빈 집합을 포함했다. 검은 픽셀과 구멍은 별도 마스크로 구분했다. [전체 수치](synthetic.csv)']
    else:
        idx={(r['table'],r['scope'],r['method'],r['region'],r['lambda'],r['metric']):r for r in rows['summary']}
        scenes=[s for s in log['scenes'] if s not in log['held']]
        if not scenes:
            (root/'RESULTS.md').write_text('CHECK · 기준 재현 실패로 실사진 분석 보류')
            return
        all5=len(scenes)==5
        main='equal_weight_5' if all5 else scenes[0]
        def item(table,scope,k,region,lam,m):
            return idx[(table,scope,k,region,lam,m)]
        def b(m,s=main):
            return item('support',s,'all','M','',m)['mean']
        def c(k,m,l=64,s=main):
            return item('full',s,k,'U',l,m)['mean']
        def pair(a,k,m,l=64,s=main):
            return item('pairs',s,a+' vs '+k,'pair',l,m)
        def table(head,data):
            lines.append('| '+' | '.join(head)+' |\n|'+'---|'*len(head)+'\n'+'\n'.join('| '+' | '.join(v if isinstance(v,str) else fmt(v) for v in r)+' |' for r in data))
        lam=log['lambdas'][0]
        lines+=['## 핵심 수치 · '+('5개 장소 균등 평균' if all5 else '부분 실행 · '+main),
                '8B는 고정 소유 영역 M, 8C의 L은 도달 가능 영역 U에서 계산했다. 공통 MAE는 각 λ에서 여섯 결과가 모두 그린 픽셀을 사후 평가했다.']
        first=[['8B','M / 전체 (%)',b('M_pct'),'—','—'],['8B','M2 / 전체 (%)',b('M2_pct'),'—','—'],
               ['8B','D − D-Oracle',b('D_room'),'—','—'],['8B','P+ − P+-Oracle',b('parent_room'),'—','—'],
               ['8B','P+-Oracle − D-Oracle',b('additional_gain'),'—','—']]
        first.extend([[f'8C λ={lam}',k,c(k,'L',lam),c(k,'coverage_pct',lam),c(k,'common_mae',lam)] for k in NAMES])
        table(['단계','측정값 또는 방법','8B 면적·MAE 차이 / 8C L','피복률 %','공통 MAE'],first)
        lines+=['P는 기존 부모 우선 방식, D는 셀별 거리 방식이다. P+는 P가 비운 셀에 후보가 있을 때만 D를 사용한다. 각 Oracle은 같은 규칙의 후보를 정답 사진으로 평가한다. P는 셀을 비울 수 있으므로 주 비교는 P+-Oracle과 D-Oracle이다.',
                '## 8B · 고정 소유 영역의 정확한 최저 MAE',
                f"평균 M은 {fmt(b('M'))}픽셀, M2는 {fmt(b('M2'))}픽셀이다. M/U는 {fmt(b('M_over_U_pct'))}%, M2/M은 {fmt(b('M2_over_M_pct'))}%다. 복수 후보를 가진 자식 셀 둘 이상이 M2에 나타난 부모는 평균 {fmt(b('multiple_child_parents'))}개, 해당 면적은 {fmt(b('multiple_child_pixels'))}픽셀이다. M이 없는 셀은 셀별 판정에서 제외했다.",
                f"평균 {fmt(b('improving_parents'))}개 부모에서 셀 선택이 더 유리했다. 이 부모들의 M 면적은 평균 {fmt(b('improving_parent_area'))}픽셀이다. 세 MAE 차이는 서로 다른 비교이며 더하지 않는다."]
        scopes=scenes+(['equal_weight_5','frames_13']+['without_'+s for s in scenes] if all5 else [])
        table(['범위','M %','M2 %','D 개선 여지','P+ 개선 여지','추가 이득'],
              [[s]+[b(m,s) for m in ('M_pct','M2_pct','D_room','parent_room','additional_gain')] for s in scopes])
        lines+=['![고정 영역](area.png)','![선택 이득](fixed_gains.png)','## 8C · 전체 Z 버퍼 탐색']
        for l in log['lambdas']:
            q=pair(QO,DO,'gain_L',l)
            lines+=[f"### λ = {l}",
                    f"여섯 방식 공통 영역은 전체의 {fmt(c(D,'common_pct',l))}%다. P+-Oracle에서 D-Oracle로 바꾸면 L이 {fmt(q['mean'])} 감소하고 피복률은 {fmt(pair(QO,DO,'coverage_change_pp',l)['mean'])}%p 변했다. L 감소·동률·증가 장수는 {q['positive']}·{q['tie']}·{q['negative']}다."]
            table(['방식','L','색 기여','구멍 기여','구멍 수','피복률 %','공통 MAE','독립 시작 L','탐색 범위'],
                  [[k]+[c(k,m,l) for m in ('L','color_term','hole_term','holes','coverage_pct','common_mae')]+
                   ([c(k,'independent_L',l),c(k,'spread',l)] if k in (PO,QO,DO) else ['—','—']) for k in NAMES])
            lines+=[f'![비교](lambda_{l}.png)']
        table(['장소','P→P+ 대체 셀','P→P+ 피복률 %p','추가 L 감소','추가 피복률 %p','두 오라클 공통 MAE 감소'],
              [[s,b('filled_cells',s),pair(P,PLUS,'coverage_change_pp',lam,s)['mean']]+
               [pair(QO,DO,m,lam,s)['mean'] for m in ('gain_L','coverage_change_pp','gain_mae')] for s in scopes])
        if all5:
            wo='without_corridor'
            lines.append(f"복도를 빼면 8B 추가 이득은 {fmt(b('additional_gain',wo))}, 8C 주 조건의 추가 L 감소는 {fmt(pair(QO,DO,'gain_L',lam,wo)['mean'])}다.")
        if all5:
            q=pair(QO,DO,'gain_L',lam)
            cov=pair(QO,DO,'coverage_change_pp',lam)
            gain=pair(QO,DO,'gain_mae',lam)
            sensitivity=[]
            for l in log['lambdas']:
                sensitivity.append([str(l),pair(QO,DO,'gain_L',l)['mean'],
                                    c(QO,'L',l)-c(DO,'independent_L',l),
                                    pair(QO,DO,'coverage_change_pp',l)['mean'],
                                    pair(QO,DO,'gain_mae',l)['mean'],
                                    c(QO,'common_mae',l)-c(DO,'common_mae',l)])
            lines.append('### 구멍 비용과 시작점에 대한 민감도')
            table(['λ','L 감소','독립 시작 L 감소','피복률 변화 %p','두 방식 공통 MAE 감소','여섯 방식 공통 MAE 감소'],sensitivity)
            lines.append('양수는 셀 단위 선택에 유리하다. 독립 시작 열은 부모 해를 물려받지 않은 D와 P+가 각각 두 순서를 시도한 결과다. λ마다 사후 공통 영역이 달라지므로 공통 MAE의 크기를 λ 간 직접 비교하지 않는다.')
            direction=lambda col: '모든 조건에서 양수' if all(r[col]>0 for r in sensitivity) else '모든 조건에서 음수' if all(r[col]<0 for r in sensitivity) else '조건별로 부호가 다르거나 동률 포함'
            lines.append(f"λ별 방향을 보면 독립 시작 L 감소는 {direction(2)}, 피복률 변화는 {direction(3)}, 두 방식 공통 MAE 감소는 {direction(4)}였다.")
            lines.insert(4,f"**정답을 이용한 셀 단위 선택의 추가 이득**은 고정 영역에서 MAE {fmt(b('additional_gain'))}였다. 전체 화면 탐색에서 주 조건 λ={lam}의 P+-Oracle 대비 D-Oracle의 L 감소는 {fmt(q['mean'])}, 피복률 변화는 {fmt(cov['mean'])}%p, 두 방식 공통 MAE 감소는 {fmt(gain['mean'])}였다. 피복률 증가·동률·감소는 {cov['positive']}·{cov['tie']}·{cov['negative']}장, 공통 MAE 개선·동률·악화는 {gain['positive']}·{gain['tie']}·{gain['negative']}장이었다.")
            lines.append('### 주 조건의 시점별 결과')
            table(['장면','시점','L 감소','피복률 변화 %p','두 방식 공통 MAE 감소'],
                  [[r['scene'],r['frame'],r['gain_L'],r['coverage_change_pp'],r['gain_mae']] for r in rows['pairs'] if r['lambda']==lam and r['left']==QO and r['right']==DO])
        lines+=['D-Oracle은 P+-Oracle의 해에서도 출발한다. L이 더 크지 않다는 부등식은 이 초기화로 보장된다. 독립 시작은 D 자체에서 출발한 두 순서 중 최저 L이다. 탐색 범위는 모든 시작·순서에서 얻은 최종 L의 최댓값과 최솟값 차이다. P와 P+는 각 두 번, D는 네 번 탐색했다. 동률이면 먼저 실행한 결과를 사용했다.',
                '고정 영역에서는 정수 합을 정확히 최소화했다. 전체 화면에서는 한 번에 한 부모 또는 한 셀을 바꾸며 최대 다섯 번 순회했다. 전역 최저값은 알 수 없다. λ는 구멍을 평가하는 가정이다. 정답을 사용하는 탐색이므로 실제 적용 성능, 깊이 정확도, 조명 원인, 새 장면 일반화 또는 분할셀 자료구조의 필수성을 주장할 수 없다.',
                '## 대표 화면',
                '8B에서 청록은 M, 금색은 M2, 어두운 배경은 평가 제외다. 오차 지도는 파랑이 감소, 주황이 증가이며 ±32에서 색을 고정했다. 8C는 새 피복을 녹색, 사라진 피복과 구멍을 자홍색으로 표시한다. 출처 색 순서는 청록·금색·보라·분홍·연두이며 입력 ID는 run.json을 따른다. 확대 위치는 M2가 가장 많은 96×96 창이다. 부모 예시는 D-Oracle이 M2 자식들에서 복수 출처를 쓴 가장 작은 부모 ID다.']
        for s,f in zip(REAL_NAMES,['0700','0250','0645','6541','0283']):
            links=[]
            for title,stem in [('8B','fixed'),('확대 B','fixed_crop'),('부모 예시','parent_example'),('8C','full'),('확대 C','full_crop')]:
                path=f'{s}/{f}/{stem}.png'
                if (root/path).exists():
                    links.append(f'[{title}]({path})')
            if links:
                lines.append(s+' '+f+' · '+' · '.join(links))
        lines+=['## 검증과 표 읽기',
                f"기준 {check['reproduction']}장 대조 최대 차이 {check['max_absdiff']:.4g}. 원래 P와 D의 공통 영역은 8B, 8C 평가 영역과 구별했다. 모든 검산은 verification.json에 기록했다.",
                'summary.csv의 n은 유효 시점 수다. 픽셀을 독립 표본으로 세지 않았다. gain은 왼쪽 비용에서 오른쪽 비용을 뺀 값이며 coverage_change_pp는 오른쪽에서 왼쪽을 뺀 값이다. positive가 개선, tie가 동률, negative가 악화다. 절대 지표의 부호는 개선 여부를 뜻하지 않는다. 분모가 없으면 평균은 빈칸이다. 시점별 NPZ는 전체 ZIP에 포함했다.']
    lines+=['## 실행','`'+log['command']+'`']
    (root/'RESULTS.md').write_text('\n\n'.join(lines)+'\n')


REAL_NAMES=['corridor','office','pipes','meadow','terrace']
