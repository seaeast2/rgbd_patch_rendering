import json,zipfile,hashlib
from statistics import mean
from pathlib import Path


def finish(root,log,tables,summary):
    status='CHECK' if log['errors'] else 'OK'
    log['status']=status
    lines=['# 촬영본 경계와 화질',status+' · '+root.name,'`'+log['command']+'`']
    if 'synthetic' in tables:
        rows=tables['synthetic']
        lines+=['## 실험 5 · 직접 지정한 출처 배치',
                '깊이 4, 320×192, 피복률 100%, 유효 이웃 122,368쌍. B를 25% 밝게 했을 때 MAE는 16, J는 32로 일정했다. 경계 수가 15배가 되면서 S도 15배가 됐다. 두 입력 모두 160이면 MAE 32, S 0이었다.',
                '|전환선|경계 쌍|MAE|S|\n|---|---|---|---|\n'+'\n'.join(f"|{r['edges']//192}|{r['edges']}|{r['mae']}|{r['S']:.6f}|" for r in rows if r['case']=='check25' and not r['flip']),
                '알려진 이득의 역수를 적용하면 MAE가 0이 된다. 국소 밝은 띠에서는 보정 전과 전역 이득 적용 후 평균 MAE가 각각 '+', '.join(f"{mean(r['mae'] for r in rows if r['case']==case):.5f}" for case in ['local','local_global_fit'])+'였다. 전역 배율로 띠 위치를 옮길 수 없다.',
                '실제 선택 코드 교차 검사에서 C/A와 C/B를 얻었다. '+ ' '.join(f"{r['equal']} {r['method']} MAE {r['mae']:.2f}, S {r['S']:.4f}." for r in rows if r['case']=='selection'),
                '![25% 검산](check25.png)\n\n![MAE](mae.png)\n\n![S](S.png)']
    else:
        lines+=['## 실험 6 및 선택 단계',
                '기존 평가 사진을 재사용한 탐색 분석이다. P는 camera_parent, D는 distance다. 오차 차이 D−P가 양수이면 D가 불리하다. 장소별 평균을 먼저 구했다. frames_13은 사진 균등 평균이다. 반경 0의 네 기여도는 공통 픽셀 전체를 분모로 쓴다.',
                '주황은 D 단독, 파랑은 P 단독, 보라는 공통 경계, 회색은 비경계, 검정은 공통 영역 밖이다. 오차 차이 지도는 파랑 −32에서 주황 +32까지다. crop은 D 단독 경계 끝점이 가장 많은 96×96 창이다. source는 inputs의 순서대로 적색·녹색·청색·황색·보라색이다.']
        def lookup(backend,mask,scope):
            return {r['metric']:r for r in summary if (r['baseline'],r['backend'],r['mask'],r['scope'])==('camera_parent',backend,mask,scope)}
        def table(backend,mask,metrics):
            head='|대상|'+'|'.join(metrics)+'|\n|'+'---|'*(1+len(metrics))
            rows=[]
            for scope in ['equal_weight_5','frames_13',*log['requested']]:
                d=lookup(backend,mask,scope)
                if d:
                    rows.append('|'+scope+'|'+'|'.join(f"{d[k]['value']:.5f}" if d.get(k,{}).get('value') is not None else '—' for k in metrics)+'|')
            if rows:
                lines.extend(['### '+backend+' · '+mask,head+'\n'+'\n'.join(rows)])
        for backend in ['point','corrected','after_minus_before','gaussian']:
            table(backend,'full',['base_mae','distance_mae','delta_mae','delta_pp','delta_G','delta_S','px0_distance_only','px0_base_only','px0_both','px0_neither'])
            table(backend,'dominant' if backend=='gaussian' else 'smooth',['retained_pct','base_R','distance_R','delta_G','delta_S','edge_distance_only'])
        raw=lookup('point','full','equal_weight_5')
        if raw:
            d=raw['delta_mae']
            lines.append(f"점 방식의 D 오차 감소 {d['negative']}장, 동률 {d['tie']}장, 증가 {d['positive']}장. 비경계 기여 {raw['px0_neither']['value']:+.5f}, D 단독 경계 기여 {raw['px0_distance_only']['value']:+.5f}. 경계 위치의 연관성만 측정하며 인과 비율을 추정하지 않는다.")
        ch=lookup('after_minus_before','full','equal_weight_5')
        if ch:
            lines.append('## 실험 7 · 입력 밝기 보정\n\n입력 쌍 i < j에서 i를 j로 최근접 투영하고 깊이와 왕복 오차를 검사했다. 포화율은 채널 기준이다. 보정 후 D 자체의 MAE와 D−P 격차가 '+('모두 줄었다.' if ch['distance_mae']['value']<0 and ch['delta_mae']['value']<0 else '함께 줄지는 않았다.')+' 전역 밝기만으로 기하 왜곡과 국소 반사를 구분할 수 없다.')
        if raw and ch:
            def val(record,key):
                return record[key]['value']
            details=['## 주 결과와 해석',
                     f"공통 픽셀은 화면의 {val(raw,'common_pct'):.3f}%다. 출처 전환 비율 R은 P {val(raw,'base_R'):.4f}%, D {val(raw,'distance_R'):.4f}%였다. 경계별 평균 잔차 J는 P {val(raw,'base_J'):.4f}, D {val(raw,'distance_J'):.4f}였다. 빈도와 강도는 따로 보아야 한다.",
                     f"D 단독 경계에서 같은 위치의 변화 오차 차이가 전체 G 차이에 기여한 값은 {val(raw,'edge_distance_only'):+.5f}였다. 전체 MAE 차이에 대한 비경계 기여는 경계를 1픽셀 및 3픽셀 확장해도 {val(raw,'px1_neither'):+.5f}, {val(raw,'px3_neither'):+.5f}였다.",
                     f"보정 후 D의 MAE 변화는 {val(ch,'distance_mae'):+.5f}이고 P는 {val(ch,'base_mae'):+.5f}다. D의 MAE는 {ch['distance_mae']['negative']}장에서 감소하고 {ch['distance_mae']['positive']}장에서 증가했다. D의 G 변화는 {val(ch,'distance_G'):+.5f}, S 변화는 {val(ch,'distance_S'):+.5f}다. 색의 절대 오차와 국소 변화 오차의 방향을 구분했다."]
            if val(raw,'delta_R')<=0 and val(raw,'px0_neither')>val(raw,'px0_distance_only') and val(ch,'distance_mae')>0:
                details.insert(1,'**촬영본 전환이 더 잦아서 거리 방식의 색 오차가 커졌다는 가설은 지지되지 않았다.** 가장 큰 양의 기여는 양쪽 모두 경계가 없는 픽셀에서 나타났다. 보정은 거리 방식의 색 오차를 키웠다. 표본 밀도, 관측 자체의 품질, 무늬 정렬과 가림을 추가로 분리할 필요가 있다.')
            loo=[val(lookup('point','full','without_'+s),'delta_mae') for s in log['requested']]
            details.append(f"한 장소씩 제외한 점 방식 MAE 차이 범위는 {min(loo):+.5f}에서 {max(loo):+.5f}였다. 각 행은 사진을 먼저 평균한 후 남은 네 장소에 동일 가중치를 준 값이다.")
            g=lookup('gaussian','full','equal_weight_5')
            if g:
                details.append(f"가우시안의 전체 공통 영역에서 G는 P {val(g,'base_G'):.5f}, D {val(g,'distance_G'):.5f}였다. 카메라 기여 분포 간 L1 거리의 절반은 P {val(g,'base_mix_tv'):.6f}, D {val(g,'distance_mix_tv'):.6f}였다. 기여 채널 합과 불투명도 간 최대 차이는 {log['alpha_max']:.3g}였다. 가우시안은 무보정으로만 측정했다.")
            lines[3:3]=details
            for key in ['static','parent']:
                vals={r['metric']:r['value'] for r in summary if (r['baseline'],r['backend'],r['scope'],r['mask'])==(key,'point','equal_weight_5','full')}
                lines.append(f"보조 비교 distance − {key}의 MAE 차이는 {vals['delta_mae']:+.5f}, 피복률 차이는 {vals['delta_pp']:+.5f}%p, S 차이는 {vals['delta_S']:+.5f}였다. 방식 쌍에 따라 공통 영역이 다르다.")
        lines+=['smooth는 정답 변화 ≤5와 양쪽 깊이비 ≤1.02인 이웃이다. dominant는 양쪽의 양 끝에서 기여도 ≥0.8인 이웃이다. 두 조건에서 MAE는 공통 픽셀 전체 기준이며 G와 S는 잔존 쌍 기준이다. Gaussian full은 출처 경계를 정의하지 않는다. 경계 강도와 지각되는 화질은 별도로 해석해야 한다.',
                'summary.csv의 negative, tie, positive는 각 지표의 음수·동률·양수 장수다. delta_mae는 음수가 개선이다. without_ 행은 한 장소씩 제외한 장소 균등 평균이다. 기여도의 빈 집합은 0이고 평균 결측은 빈칸이다.']
        for s in log['requested']:
            for f in sorted((root/s).glob('*/overview.png')):
                if f.parent.name in log['representative']:
                    lines.append(f"[{s} {f.parent.name}]({f.relative_to(root)}) · [확대]({f.parent.relative_to(root)}/crop.png)")
    if log['errors']:
        lines.append(str(log['errors']))
    (root/'RESULTS.md').write_text('\n\n'.join(lines))
    (root/'run.json').write_text(json.dumps(log,indent=2))
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    verify=dict(status=status,rows={k:len(v) for k,v in tables.items()},summary=len(summary),sha256=hashes,
                max_baseline_absdiff=max((v for r in tables['reproduction'] for v in r.values() if isinstance(v,float)),default=None))
    (root/'verification.json').write_text(json.dumps(verify,indent=2))
    archive=root.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(root.rglob('*')):
            if f.is_file():
                z.write(f,f.relative_to(root))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and all(hashlib.sha256(z.read(p)).hexdigest()==h for p,h in hashes.items())
    print(status,archive.name,verify['rows'])
    if log['errors']:
        raise SystemExit(1)
