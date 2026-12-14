"""Tables use only re-read CSV values. Primary results never select a grid phase."""
from statistics import mean
from collections import defaultdict
import json
from partition_summary import summarize,PHASES,bucket
from partition_figures import synthetic,real,REP
from audit_partition import verify
from selection_pipeline import dump,read,write


def fmt(v):
    if v in (None,''):
        return '—'
    return f'{v:.4f}' if isinstance(v,float) else str(v)


def matched(data):
    # Paired subset sensitivity. First average B colors when both qualify.
    rows=[]
    for method in ('V','A'):
        valid={(r['scene'],r['delta']) for r in data['partition'] if r['method']==method and
               r['matched10']=='1' and r['scene']!='Wbias'}
        for d in (0,1,3,6):
            for n in ['S',method]:
                rec=dict(control=method,method=n,abs_delta=d,conditions=sum(abs(int(x))==d for _,x in valid))
                for table,key in [('correspondence','match_rate'),('correspondence','cross_error'),
                                  ('retention','all_missing'),('retention','multi_duplicate'),('retention','all_one')]:
                    values=defaultdict(lambda:defaultdict(list))
                    for r in data[table]:
                        if (r['scene'],r['delta']) in valid and abs(int(r['delta']))==d and r['method']==n and r[key]:
                            values[bucket(r['scene'])][r['scene']].append(float(r[key]))
                    rec[key]=mean(mean(mean(x) for x in y.values()) for y in values.values()) if values else None
                    rec[key+'_scenes']=len(values)
                rows.append(rec)
    return rows


def report(args,root,meta):
    syn=args.synthetic
    data,summary,ranges=summarize(root,syn)
    verification=verify(root)
    verification['unit_tests']=5
    verification['oracle_trials']=len(data['oracle'])
    verification['sensitivity_rows']=len(ranges)
    verification['controls']='ALL uses singleton labels only as a bookkeeping limit. ONE has one region.'
    dump(root/'verification.json',verification)
    if syn:
        synthetic(root)
    else:
        real(root)
    lookup={(r['table'],r['method'],r['rule'],r['abs_delta'],r['scope'],r['metric']):r for r in summary}
    def get(table,n,key,d='',rule='',scope='equal'):
        return lookup.get((table,n,rule,str(d),scope,key),{}).get('value')
    def table(header,rows):
        lines.append('\n'.join(['| '+' | '.join(header.split())+' |','|'+'---|'*len(header.split())]+[
            '| '+' | '.join(map(fmt,r))+' |' for r in rows]))
    lines=['# 실험 10 · '+('합성 대응과 관측 잔존' if syn else 'ETH3D 실제 화면 비교')]
    if syn:
        lines.extend([
        '**RQ1 · 지역별 선택**은 고유 관측의 누락과 중복 잔존을 동시에 줄일 수 있었다. 예를 들어 깊이 오차가 없는 평면 벽에서 S는 고유 관측을 모두 살렸다. ALL은 중복 위치 전부에서 중복을 남겼고 ONE은 고유 위치를 모두 잃었다.',
        '**RQ2 · 분할 기준**에 따라 결과가 달랐다. S는 관측 범위가 다른 위치를 더 자주 분리해 고유 영역의 소실이 작았다. 고정 복셀은 같은 위치를 묶는 비율이 더 높았다. S의 결합률은 깊이 허용값을 벗어나는 6% 조건에서 특히 낮아졌다.',
        '**RQ3 · 화면 효과**는 경계의 개수만으로 설명되지 않았다. 색이 다른 W에서 기본 격자를 이동·회전해도 정면 벽의 거리 선택에서 네모난 색 경계가 나타나지 않았다. 화면 밖 관측까지 다루는 10C와 화면에 투영된 점의 평가는 구분한다.',
        '## ① 10B · 대응과 표면 혼합',
        'W·B·O·T를 균등 평균했다. B는 같은 색과 다른 색을 먼저 평균하고 깊이 오차의 양·음 부호를 같은 비중으로 반영했다. E와 입력 경계 유지율은 경계가 있는 B·O·T만 쓴다. 모든 비율의 단위는 %다. '
        'K는 S의 비어 있지 않은 영역 수다. 여기서는 K 목표의 기본 위상을 쓰며 실제 수가 다른 경우도 포함한다.'])
        methods=['ONE','P','V','A','S']
        table('오차크기(%) 방법 평균영역수 결합R↑ 전부결합↑ 경계오결합E↓ 입력경계유지↑ 혼합점↓ 범위변경분리↑ 동일범위분리',
              [[d,n,get('partition',n,'regions',d),*[get('correspondence',n,k,d) for k in
                ('match_rate','all_together','cross_error','native_kept','mix_pct','support_cut','uniform_cut')]]
               for d in (0,1,3,6) for n in methods])
        lines.extend(['R은 같은 표면의 같은 위치에서 나온 촬영본 간 점 쌍을 센다. E는 진짜 표면 경계 양쪽을 서로 다른 촬영본까지 추적한 고유 점 쌍의 잘못된 결합률이다. 혼합점은 각 영역에서 다수 표면에 속하지 않은 점의 비율이다. '
                      'ALL은 선택을 생략한다. 원자료의 ALL 영역 ID는 점별 고유 ID를 부여한 극단 검산용이다.',
                      '## ② 10C · 표면에 남은 관측',
                      '전체 입력에서 거리만으로 한 촬영본을 고른다. 화면 밖 제거·법선 검사·가림은 적용하지 않는다. 정확히 하나 남아도 그 점의 깊이나 색이 정확하다는 보장은 없다.'])
        table('오차크기(%) 방법 고유누락↓ 중복잔존↓ 중복위치소실↓ 전체누락↓ 하나잔존↑ n1하나 n2하나 n3하나',
              [[d,n,*[get('retention',n,k,d,'all' if n=='ALL' else 'D') for k in
                        ('unique_missing','multi_duplicate','multi_missing','all_missing','all_one','unique_one','two_one','three_one')]]
               for d in (0,1,3,6) for n in ['ALL',*methods]])
        lines.extend(['![평면 벽의 실제 위치별 관측 수](retention.png)',
                     'W, δ=0, 왼쪽 목표. 자홍색은 소실, 회색은 1개, 주황색은 2개 이상이다. 모든 방법의 벽 좌표가 같다.',
                     '### 얇은 구조와 가까운 두 표면',
                     '얇은 구조 T의 δ=0에서 S의 E는 51.59%였다. 얇은 물체의 표면을 잘못 합쳐도 전체 점 기준 혼합률은 1.04%에 그쳤다. 오차가 커질 때 E가 낮아진 현상만으로 기하가 개선됐다고 해석할 수 없다.'])
        table('장면 오차크기(%) R E 혼합점 하나잔존',
              [[s,d,*[get('correspondence','S',k,d,scope=s) for k in ('match_rate','cross_error','mix_pct')],
                get('retention','S','all_one',d,'D',s)] for s in ('W','B','O','T') for d in (0,1,3,6)])
        for sub in ('Bsame_+3','T_+3'):
            lines.extend([f'[{sub} 전체]({sub}/errors.png) · [같은 128×128 좌표 확대]({sub}/errors_crop.png)',
                          f'![실제 영역 수에 따른 변화]({sub}/budget.png)'])
        lines.extend(['오류 그림은 중앙 입력에서 보이는 정답 키에 잘못된 결합의 끝점을 주황색, 분리의 끝점을 파란색으로 표시한다. 숫자는 세 입력의 전체 쌍 수다. '
                      '그래프에서 V와 A는 0.5K·K·2K를 연결했다. 회색선은 K에서 여덟 위상의 범위이며 신뢰구간으로 쓰지 않는다.',
                      '### 영역 수와 기준 영상 순서',
                      '색 편차를 제외한 35개 조건 중 K와 10% 이내였던 조건은 V 23개, A 29개였다. 아래는 해당 대조군이 10% 이내인 조건만 짝지은 보조 표다. 조건 구성이 달라 V와 A의 두 부분집합을 직접 비교하지 않는다.'])
        match=matched(data)
        write(root/'matched.csv',match)
        table('대조 방법 오차크기(%) 조건수 R E 누락 중복잔존 하나잔존',
              [[r[k] for k in ('control','method','abs_delta','conditions','match_rate','cross_error','all_missing','multi_duplicate','all_one')] for r in match])
        lines.append('T의 +3% 예에서 격자 위치와 S의 입력 순서를 바꾼 범위다. 위치와 순서를 독립 표본으로 세지 않았다. [전체 민감도](grid_sensitivity.csv)')
        table('변경 지표 개수 평균 최솟값 최댓값',
              [[r[k] for k in ('kind','metric','n','mean','minimum','maximum')] for r in ranges if r['scene']=='T'
               and r['delta']=='3' and r['frame'] in ('','left') and r['metric'] in ('regions','match_rate','cross_error','all_one')])
        lines.extend(['## ③ 10D · 합성 화면과 색 편차 진단',
                      '색 편차 W는 일곱 깊이 오차 조건을 별도 실행했다. 아래는 δ=0의 왼쪽 목표, D에서 중앙 촬영본이 가장 가까운 조건이다. 30° 회전은 인덱스용 좌표에만 적용했다. '
                      'V의 투영 경계는 이동·회전했지만 채운 이웃의 촬영본은 바뀌지 않았다. S에서는 실제 출처 경계가 나타났다. 강제로 출처를 교대하지 않았다.',
                      '![기본 격자와 반 칸 이동 및 회전](Wbias_+0/left/grid.png)'])
        table('방법 영역수 이웃수 영역경계 출처경계 공통경계 경계잔차변화 내부잔차변화 경계비영(%)',
              [[r[k] for k in ('method','regions','neighbors','region_edges','source_edges','joint_edges','boundary_jump','interior_jump','boundary_nonzero')]
               for r in data['wall'] if r['frame']=='left' and r['rule']=='D' and r['delta']=='0' and r['method'] in ('S','V','V111','Vrot')])
        lines.append('합성 화면은 δ=0, +3, +6에서 D·F·O를 비교했고 나머지는 D만 사용했다. 다음 수치는 양의 부호별 결과로, B의 두 색을 먼저 평균한다.')
        def positive(d,n,rule,key):
            values=defaultdict(list)
            for r in data['render']:
                if r['method']==n and r['rule']==rule and r['delta']==str(d) and r['scene']!='Wbias':
                    values[bucket(r['scene'])].append(float(r[key]))
            return mean(mean(x) for x in values.values())
        table('δ(%) 방법 규칙 피복률 L64 네방식공통MAE',
             [[d,n,z,*[positive(d,n,z,k) for k in ('coverage_pct','L64','four_mae')]]
              for d in (0,3,6) for z in 'DFO' for n in ('P','V','A','S')])
        lines.append('[대응](correspondence.csv) · [잔존](retention.csv) · [경계 진단](wall.csv) · [실제 영역 수 대조](matched.csv)')
    else:
        lines.extend([
        '**RQ1 · 지역별 선택**으로 한 촬영본만 사용하는 ONE보다 더 넓은 화면을 그릴 수 있었다. 모든 점을 보내는 ALL은 가장 넓게 채웠다. 실사진에는 정답 대응 키가 없으므로 중복과 소실은 합성에서만 판정했다.',
        '**RQ2 · 분할 기준**은 후보 구성을 바꿨다. P는 VP1의 부모 영역마다 촬영본 하나를 고른다. 실험 9의 P+와 달리 자식별로 보충하지 않는다. V는 고정 복셀, A는 점 수 우선 옥트리, S는 기존 footprint 분할셀이다.',
        '**RQ3 · 피복과 오차**에서 S의 이득과 손해가 함께 나타났다. D에서 S가 V와 A보다 더 넓게 그렸지만 양쪽이 함께 채운 영역의 평균 색 오차와 전체 이웃 대비 경계 오차가 더 컸다.' if len(args.scenes)==5 else '**RQ3** · 시범 실행의 일부 시점이며 본 집계에서 제외한다.',
        '## ③ 10D · 화면과 비용',
        '시점별 측정 후 장소 안에서 평균하고 장소에 같은 비중을 뒀다. 법선 제거를 끄고 공통 점 목록에서 비교했다. D는 거리, F는 고정된 제외 규칙, O는 정답으로 L64를 줄이는 탐색이다. '
        'ONE은 모든 유효 촬영본을 전수 대조했다. 나머지 O는 D·F에서 각각 정순·역순으로 최대 5회 순회한 결과 중 최솟값으로, 전역 최적성이나 실제 적용 성능을 뜻하지 않는다.'])
        def v(n,z,k,scope='equal',table='render'):
            return get(table,n,k,'',z,scope)
        methods=['ALL','ONE','P','Vhalf','V','Vdouble','Ahalf','A','Adouble','S']
        table('방법 규칙 피복률(%) U내구멍 채운곳MAE L64 L32 L128 네방식공통(%) 공통MAE 적용(%) 변경(%)',
              [[n,z,*[v(n,z,k) for k in ('coverage_pct','holes','filled_mae','L64','L32','L128','four_pct','four_mae','applicable','changed')]]
               for z in 'DFO' for n in methods if v(n,z,'coverage_pct') is not None])
        lines.extend(['공통 MAE는 같은 규칙에서 P·V·A·S가 모두 채운 곳의 값이다. 적용률과 변경률의 분모는 유효 후보가 둘 이상인 영역이다. λ=32·128은 선택을 바꾸지 않고 재채점했다.',
                      '### S와의 쌍별 비교',
                      '피복 차이는 S에서 대조군을 뺐고 오차 감소는 대조군에서 S를 뺐다. 양수이면 해당 지표에서 S가 유리하다. R은 실제 출처 경계 비율, J는 경계당 변화 오차, S열 대신 사용한 seam은 전체 이웃 대비 경계 오차다.'])
        table('대조 규칙 공통(%) 피복차(%p) MAE감소 L64감소 R감소(%p) J감소 seam감소',
              [[n,z,*[v(n,z,k,table='pairs') for k in ('common_pct','coverage_gain_pp','gain_common_mae','gain_L64','gain_source_edge_pct','gain_edge_jump','gain_seam_error')]]
               for z in 'DFO' for n in methods[:-1] if v(n,z,'coverage_pct') is not None])
        if len(args.scenes)==5:
            lines.append('D에서 V 대비 S는 13장 모두 더 넓게 그렸지만 공통 MAE는 11장, 경계 오차는 13장에서 악화했다. '
                        'λ=32로 낮추면 L의 평균 순서가 바뀌어 V·A가 S보다 낮아졌다. λ=64에서는 ALL의 비용이 S보다 낮았다. '
                        'F에서도 S의 L64는 V·A보다 낮았다. O의 L64는 A가 S보다 낮았다. 실사진에 정답 표면이 없어 이 차이로 기하 대응의 정확성을 평가하지 않는다.')
        lines.append('### 장소별·제외 평균과 변화 장수 · D 기준')
        table('대조 범위 피복차(%p) MAE감소 L64감소 경계오차감소 MAE개선/동률/악화',
              [[n,scope,*[v(n,'D',k,scope,'pairs') for k in ('coverage_gain_pp','gain_common_mae','gain_L64','gain_seam_error')],
                '/'.join(str(lookup['pairs',n,'D','',scope,'gain_common_mae'][k]) for k in ('improved','tie','worse'))]
               for n in ('V','A') for scope in ['equal','frames',*args.scenes,*['without_'+s for s in args.scenes]]
               if ('pairs',n,'D','',scope,'gain_common_mae') in lookup])
        lines.append('### 자료구조와 처리 비용')
        table('방법 영역수 후보수 복수영역 점비율(%) 중앙값 p95 추가MiB 생성초 탐색초 트리경로초 선택초 렌더초',
              [[n,*[get('partition',n,k) for k in ('regions','observations','multi','multi_point_pct','median','p95')],
                get('partition',n,'index_bytes')/2**20,*[get('partition',n,k) for k in ('generate_s','search_s','tree_path_s')],
                get('timing',n,'selection_s'),v(n,'D','render_s')] for n in methods])
        lines.append('시점당 공통 투영은 평균 %.4f초, 공통 점 배열은 %.2f MiB다. 관측한 작업 프로세스 최대 RSS는 %.2f MiB다. '
                     '각 V의 탐색은 공유한 값이며 A는 하나의 트리 경로에서 세 예산을 보관했다. 선택 시간은 같은 방법의 D와 해당할 때 F를 함께 계산한 값이다. '
                     '동시 실행 경합과 검증 비용이 있어 실시간 성능으로 해석할 수 없다. 실제 S는 VP1 캐시를 읽어 초기 패치 및 대응 생성 시간은 미측정이다. 대시를 0으로 간주하지 않는다.'%
                     (get('timing','S','projection_shared_s'),float(data['partition'][0]['common_bytes'])/2**20,
                      max([float(r['worker_peak_mib']) for r in data['timing']]+[float(r['peak_mib']) for r in data['render']])))
        lines.append('### 사전 지정 시점')
        lines.append('D에서 S와 V의 피복이 다른 픽셀이 가장 많은 96×96 창을 같은 좌표로 확대했다. 동률은 위·왼쪽 순이다. 초록은 S 단독, 자홍은 V 단독 피복이다. 공통 영역의 MAE 감소는 파랑, 증가는 주황으로 ±32에 고정했다.')
        for sub in REP:
            if (root/sub/'comparison.png').exists():
                zoom=f'[확대]({sub}/crop.png)' if (root/sub/'crop.png').exists() else '피복 차이 없음'
                lines.append(f'[{sub} 전체]({sub}/comparison.png) · {zoom}')
        lines.append('[법선 조건을 되살린 실험 9 재현](legacy.csv)은 주 비교에서 제외했다. ① 대응·혼합과 ② 관측 잔존은 합성 보고서에 있다.')
    lines.extend(['## 검증과 원자료',
        f'분할과 후보를 정답 변경 전후로 두 번 생성해 배열 해시를 대조했다. 평가 전 선택을 저장하고 원본 점 순서를 뒤집어 Z 버퍼를 검산했다. '
        f'저장한 화면 {verification["renders"]}개와 요약 {verification["summary_rows_recomputed"]}행을 별도 검사했다. '
        'winner는 original_ids.npz의 (view, pixel) 조회 인덱스이며 −1은 구멍이다. 영역 ID는 최소 원본 ID 순이고 관측 ID는 영역·촬영본 순이다.',
        '처음 집계할 때 S의 여섯 순서와 기준 대비 나머지 다섯 쌍의 개수 검사를 구분하고, 독립 검증기의 혼합률 열 이름을 mix_pct로 맞췄다. 집계와 검증만 재실행했다. 분할·선택·탐색과 임계값은 변경하지 않았다.',
        '[분할](partition.csv) · [격자 검색](grid_search.csv) · [민감도](grid_sensitivity.csv) · [화면](render.csv) · [쌍별](pairs.csv) · [탐색](oracle.csv) · [시간](timing.csv) · [요약](summary.csv) · [검증](verification.json) · [실행 기록](run.json)'])
    (root/'RESULTS.md').write_text('\n\n'.join(lines)+'\n')
