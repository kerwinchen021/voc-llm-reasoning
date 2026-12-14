"""Add a current, source-locked research update before the preserved Nov12 PDF.

Use the bundled ReportLab/pypdf Python only after cloud close, result audits and
temporary-resource cleanup. This script adds no inference or training requests.
"""
from pathlib import Path
from hashlib import sha256
from xml.sax.saxutils import escape
import argparse,json,subprocess,sys
from reportlab.platypus import BaseDocTemplate,PageTemplate,Frame,PageBreak,Image
from pypdf import PdfReader,PdfWriter
from scripts import build_voc_methods_report as h
from scripts.audit_compare_study import require

ROOT=Path(__file__).resolve().parents[1]
FIRST=Path('artifacts/dense-stop-20261113')
REPAIR=Path('artifacts/repair-long-rescue-20261113')
FINAL=Path('artifacts/frozen-dense-confirm-20261113')
OLD=Path('output/pdf/VoC_全阶段方法与结果总结_2026-11-12.pdf')
PDF=Path('output/pdf/VoC_全阶段方法与结果总结_2026-11-13.pdf')
MANIFEST=PDF.with_suffix('.sources.json')
TMP=Path('tmp/pdfs/voc-nov13-update')


def read(p):return json.loads((ROOT/p).read_text())
def pct(v):return '不可达' if v is None else f'{100*v:.2f}%'
def val(v,d=2):return '不可达' if v is None else f'{v:,.{d}f}'
def gap(v,suffix='pp'):return '不可达' if v is None else f'{v:+.2f}{suffix}'
def short(s):return s.split('::')[-1].replace('_batch_8','').replace('DenseStop_','')


def build(commit):
    require(len(commit)==40,'Use a full pushed evidence commit')
    require(subprocess.check_output(['git','ls-remote','origin','refs/heads/panfeng-jiang'],text=True).split()[0]==commit,
        'Push the complete evidence before PDF authoring')
    a=read(FINAL/'analysis/ANALYSIS.json');old=read(FIRST/'analysis/ANALYSIS.json')
    cleanup_name='CLEANUP_VERIFIED.json' if (ROOT/FINAL/'CLEANUP_VERIFIED.json').exists() else 'CLEANUP_PENDING_APPROVAL.json'
    audit=read(FINAL/'AUDIT.json');cleanup=read(FINAL/cleanup_name)
    require(audit['status']=='passed' and read(FINAL/'EXPORT_VALIDATION.json')['png_visual_qa_confirmed']
        and cleanup['running_instances']==0 and cleanup['original_disks_preserved'],
        'Require audited results, inspected figures and verified stopped-resource status')
    deleted=cleanup['status']=='temporary_resources_deleted_originals_preserved'
    require(deleted or cleanup['status']=='temporary_stopped_retained_pending_user_approval','Unknown cleanup status')
    require(read(REPAIR/'TRAINING_AUDIT.json')['status']=='passed'
        and read(REPAIR/'LONG_LABEL_AUDIT.json')['collection_complete'],'Require complete negative training evidence')
    allocations=[read(p/'FINAL_ALLOCATION.json') for p in (FIRST,Path('artifacts/paired-repair-20261113'),REPAIR,FINAL)]
    require(all(r['status']=='closed_gpu_stopped' for r in allocations)
        and allocations[-1]['closed_cumulative_conservative_planning_usd']<=80.,'Unresolved allocation')
    byid={r['configuration_id']:r for r in a['points']};direct=a['primary_direct_contrast']
    primary,baseline=[byid[direct[k]] for k in ('candidate','baseline')];n=a['questions']
    contrasts=read(FINAL/'analysis/EXPLORATORY_CONTRASTS.json')['contrasts']
    short_lock,long_lock=[read(REPAIR/f'run/round-{r}/PRIMARY_LOCK.json') for r in ('short','long')]
    qualification=read(Path('artifacts/isoaccuracy-qualification-20261113/QUALIFICATION.json'))
    anchor=read(Path('artifacts/repair-stop-anchor-20261113/run/PROBE.json'))
    generalization=read(REPAIR/'GENERALIZATION_DIAGNOSTICS.json')
    require(read(REPAIR/'GENERALIZATION_VALIDATION.json')['png_visual_qa_confirmed'],
        'Inspect the training diagnosis figure before PDF authoring')
    transfer_root=Path('artifacts/dense-curve-transfer-20261113')
    transfer=read(transfer_root/'TRANSFER.json')
    require(read(transfer_root/'VALIDATION.json')['png_visual_qa_confirmed'],
        'Inspect the frozen-curve prediction check before PDF authoring')
    next_estimate=read(Path('artifacts/research-next-compute-20261113/ESTIMATE.json'))
    clocks=read(FINAL/'batch-clocks/BATCH_CLOCKS.json')
    agreement=read(FINAL/'SERVING_AGREEMENT.json')
    joint_agreement=next(r for r in agreement['records'] if r['configuration_id']==direct['candidate'])
    pages=[];sources={}
    url=f'https://github.com/kerwinchen021/voc-llm-reasoning/blob/{commit}/'
    def remember(path):
        path=Path(path);data=(ROOT/path).read_bytes()
        locked=subprocess.check_output(['git','show',commit+':'+path.as_posix()],cwd=ROOT)
        require(data==locked,'PDF evidence differs from pushed snapshot: '+str(path))
        sources[path.as_posix()]=dict(sha256=sha256(data).hexdigest(),bytes=len(data))
    source_paths=[OLD,OLD.with_suffix('.sources.json'),Path('docs/TRAINING_HISTORY.md'),Path('docs/DENSE_STOP_RESULTS.md'),
        Path('docs/PAIRED_REPAIR_LONG_RESULTS.md'),Path('docs/FROZEN_DENSE_CONFIRMATION_RESULTS.md'),
        Path('docs/FROZEN_DENSE_CONFIRMATION_PROTOCOL.md'),Path('docs/NEXT_OPTIMIZATION_COMPUTE.md'),
        Path('artifacts/research-next-compute-20261113/PRELIMINARY.json'),Path('artifacts/research-next-compute-20261113/ESTIMATE.json'),
        Path('scripts/build_voc_nov13_update.py'),Path('scripts/build_voc_methods_report.py'),
        Path('artifacts/repair-stop-anchor-20261113/run/PROBE.json'),Path('artifacts/isoaccuracy-qualification-20261113/QUALIFICATION.json')]
    source_paths.extend(transfer_root/name for name in ('REGISTRATION.json','FROZEN_MODEL.json','TRANSFER.json','VALIDATION.json'))
    for p in (FIRST,Path('artifacts/paired-repair-20261113'),REPAIR,FINAL):
        source_paths.extend(p/nm for nm in ('FINAL_ALLOCATION.json','SOURCE_INTEGRITY.json') if (ROOT/p/nm).exists())
    for p in (FIRST,FINAL):
        source_paths.extend(p/nm for nm in ('AUDIT.json','analysis/ANALYSIS.json','analysis/measurements.csv','analysis/EXPLORATORY_CONTRASTS.json','EXPORT_VALIDATION.json'))
    source_paths.extend(REPAIR/nm for nm in ('TRAINING_AUDIT.json','LONG_LABEL_AUDIT.json','GENERALIZATION_DIAGNOSTICS.json',
        'GENERALIZATION_VALIDATION.json','run/round-short/PRIMARY_LOCK.json','run/round-long/PRIMARY_LOCK.json'))
    source_paths.extend(FINAL/nm for nm in (cleanup_name,'MODEL_BACKUP_VERIFIED.json','SERVING_AGREEMENT.json','FORECAST_CHECK.json',
        'batch-clocks/BATCH_CLOCKS.json','curve-fits/CURVE_FITS.json','figures/FIGURE_PROVENANCE.json','run/model/CONFIRMATION_LOCK.json','run/EVALUATION_LOCK.json'))
    source_paths.extend(FINAL/name for name in ('joint-surfaces/SURFACES.json','joint-surfaces/FIGURE_PROVENANCE.json'))
    source_paths.extend(FINAL/name for name in ('tail-trace/TAIL_TRACE.json','tail-trace/FIGURE_PROVENANCE.json'))
    for p in dict.fromkeys(source_paths):remember(p)
    def image(path,height=None):
        remember(path);im=Image(str(ROOT/path));return Image(str(ROOT/path),width=h.CW,height=height or h.CW*im.imageHeight/im.imageWidth)
    def refs(*paths):
        return h.p('本页来源： '+' · '.join(f'<link href="{url}{p}" color="#008c91">{escape(Path(p).name)}</link>' for p in paths),'source')
    def page(title,subtitle,*items):pages.append((title,[h.text(title,'title'),h.text(subtitle,'subtitle'),*items]))
    def interval(r):
        b=r['bootstrap_95']
        return f'[{b[0]:+.2f}, {b[1]:+.2f}]' if b is not None else f"未给无条件区间；可达{100*r['feasible_resample_fraction']:.2f}%"
    def resource(metric,v):return val(None if v is None else v*(1000 if metric=='gpu_usd_per_query' else 1),3 if metric=='gpu_usd_per_query' else 2)
    labels={'full_generated_tokens':'tokens/题','gpu_usd_per_query':'GPU美元/千题','request_latency_mean_seconds':'响应秒/题'}
    blocks=a['blocks'];total=allocations[-1]['closed_cumulative_conservative_planning_usd']
    page('VoC：全阶段方法与结果总结','2026-11-13更新 · 当前结果置前，随后保留2026-11-12原24页历史档案',
        h.note(f"本次冻结确认：VoC {round(primary['accuracy']*n)}/{n}，Fixed512 {round(baseline['accuracy']*n)}/{n}；准确率差{direct['accuracy_difference_pp']:+.2f}pp，tokens节省{direct['token_saving_percent']:+.2f}%，响应节省{direct['latency_saving_percent']:+.2f}%，GPU美元节省{direct['gpu_dollar_saving_percent']:+.2f}%。"),
        h.text('预先次要token0.04答对54/64 vs52/64，少8.49% tokens、7.66%平均响应，但GPU美元多6.81%；准确率差未校正区间[-4.69,+9.38]pp。它保留为次要结果，不替换主设置。','small'),
        h.section('三个实验：以全部对照前沿为参照'),
        h.table(['实验','本次新题样本结果'],[
            ['① 同为75%样本准确率','；'.join(labels[r['metric']]+'节省'+gap(r['saving_percent'],'%') for r in a['equal_accuracy'] if r['target_accuracy']==.75)],
            ['② 相同资源','；'.join(labels[r['metric']]+'上限：'+gap(r['advantage_pp']) for r in a['equal_budget'] if r['cap_reference']==direct['baseline'])],
            ['③ 联合约束','；'.join('/'.join(labels[m] for m in r['metrics'])+'：'+gap(r['advantage_pp']) for r in a['joint_budget'] if r['cap_reference']==direct['baseline'])],
        ],[1,4]),
        h.section('今晚完成了什么'),
        h.text('35配置新题研究完成后，又训练了两轮共10份纠错/误伤LoRA模型，均未通过开发门槛；保留负结果，不部署。随后用未用过的新题冻结确认旧joint0.12，保留全部19配置及15个对照。'),
        h.text(f'四个区间累计保守规划USD{total:.5f}，上限USD80。全部GPU已停止；'+('本轮临时VM、启动盘和镜像已删除。' if deleted else '本轮临时VM、启动盘和镜像仍保留，自动审批要求用户明确批准这三个目标后才能删除，存储费仍可能继续。')+'原两台停止VM及磁盘保留。该金额不是Google账单或优惠券余额。','small'),
        h.text('阅读顺序：本更新先给出方法、三个实验、完整配置表、计时诊断和预算；后附原24页历史。原档案中的“当前结果/预算”仅代表2026-11-12，不是今天的最终状态。','small'),
        refs(FINAL/'analysis/ANALYSIS.json',FINAL/'FINAL_ALLOCATION.json',FINAL/cleanup_name))
    page('今晚的方法、数据与训练地点','固定基础LLM；训练的是独立控制器，不是从头训练回答模型',
        h.table(['阶段','真实计算与结果','地点'],[
            ['Dense Stop','128新拟合题；1792动作请求；32题资源校准；64新test题×35配置。原LoRA不变，CPU拟合残差头。','新加坡L4'],
            ['三动作纠错/误伤','四折＋最终模型，共5模型、每份4epochs；20.76分钟。开发门槛失败，未新测。','新加坡L4'],
            ['长动作恢复＋四动作','补齐缺失48请求，长动作合计768；再训练5模型约20.83分钟。开发门槛失败，未新测。','同一L4'],
            ['冻结旧策略确认',f'固定joint0.12主设置，4候选＋15对照；{n}新题×19配置，无训练、无重新校准。','同一L4'],
            ['本地复核与作图','官方评分、完整tokens、策略数学、源码/权重哈希、物理时钟、bootstrap、PDF。','Mac CPU'],
        ],[1.05,3.1,.85],tiny=True),
        h.section('保留真实配对信息'),
        h.text('训练题总数1024＝896旧题＋128新题。384道旧题有真实2次同前缀配对，128道新题有真实4次配对；另512道只存聚合结果，不伪造联合纠错事件。新增长动作96上下文×8题＝768请求，和原1792请求共2560条。'),
        h.text('所有正式训练都在Google Cloud asia-southeast1-c、g2-standard-4、单张NVIDIA L4 24GB。基础Qwen3-0.6B冻结；新LoRA控制器约121.7万可训练参数。四个云端运行区间逐一闭账，没有预算重置。','small'),
        refs('docs/TRAINING_HISTORY.md',REPAIR/'TRAINING_AUDIT.json',REPAIR/'LONG_LABEL_AUDIT.json'))
    page('Dense Stop：旧探索性优势','独立64题×35配置；该结果促成随后提前登记的冻结确认',
        h.table(['比较','实际结果'],[
            ['原预选token0.04主设置','46/64 vs Fixed512 48/64；省14.76% tokens、13.73%时间。少答对2题，未达到同质量目标。'],
            ['探索性joint0.12','48/64 vs 48/64；省21.08% tokens、20.16%时间、4.62%GPU美元。准确率差95%区间[-7.81,+7.81]pp。'],
            ['完整20 vs15前沿','75%样本准确率省17.77% tokens；Fixed512 token上限下-0.32pp。前沿不能替换预选主设置。'],
        ],[1.2,3.8],tiny=True),
        image(FIRST/'figures/03-measured-cost-support.png'),
        h.text('这35个点全部实测。插值只在观测凸包内，红线包含baseline；不强制U形。原测试题不用于本次确认，也不与本次样本适应性合并。','small'),
        refs('docs/DENSE_STOP_RESULTS.md',FIRST/'analysis/ANALYSIS.json'))
    page('新LoRA：两轮训练均未通过','负结果同样完整保留；没有把开发数据包装成新独立测试',
        h.text('模型分开估计STOP成功率p0、失败后被动作修复的概率r、成功后被动作损害的概率h，并用g=(1-p0)r-p0h计算动作增益；另学token长度。损失包含边际BCE、真实条件二项似然和长度Huber。'),
        h.table(['方法','开发诊断','决定'],[
            ['三动作LoRA',f"相同tokens差{short_lock['same_token_advantage_pp']:+.3f}pp；price{short_lock['primary_price']}",'未通过，不部署'],
            ['四动作LoRA',f"相同tokens差{long_lock['same_token_advantage_pp']:+.3f}pp；price{long_lock['primary_price']}",'未通过，不部署'],
            ['固定STOP锚点','三动作-2.728pp；四动作-1.794pp','两项均未通过'],
            ['同质量15%节省筛选',f"实际节省{qualification['token_saving_percent']:+.2f}%（即更多tokens）",'未通过'],
        ],[1.2,2.75,1.05],tiny=True),
        image(REPAIR/'development/repair-development.png'),
        h.text('四动作主设置训练MC准确率79.10% vs Fixed512 78.71%，但tokens为1103.38 vs868.82，多27.00%。完整对照前沿在相同质量下约803.68tokens，故该筛选更差。两个比较参照不同，应分别解释。','small'),
        refs('docs/PAIRED_REPAIR_LONG_RESULTS.md',REPAIR/'run/round-long/PRIMARY_LOCK.json','artifacts/isoaccuracy-qualification-20261113/QUALIFICATION.json'))
    page('为什么新控制器仍然没学好','训练数据诊断：在本次确认答案打开前完成，不新增选择器',
        image(REPAIR/'generalization/repair-generalization.png'),
        h.text('128道新训练题中，68道四次STOP全部正确，因此没有修复试验；83道最多只有一次修复试验，另25道没有误伤试验。四动作模型留出题对长推理的平均成功率预测90.7%，实际采样80.5%；状态收益的Spearman相关仅0.12-0.17。'),
        h.text('C512平均预测收益11.17pp，配对观测均值10.55pp，二者接近但逐状态相关仅0.139。平均概率校准与算力分配是不同问题；仅修改STOP概率的固定锚点也已失败。','small'),
        h.text('拟合与留出分数差距、条件事件稀疏和概率偏乐观均为实际诊断。它们支持优先增加多样问题上的真实配对及独立校准，而不是只增加epoch；不能单凭这张图确定唯一失败原因或宣称已修复。OOF仍复用上游数据和选参，不是完整嵌套泛化估计。','small'),
        refs(REPAIR/'GENERALIZATION_DIAGNOSTICS.json',REPAIR/'GENERALIZATION_VALIDATION.json'))
    page('实验①：相同准确率，资源少多少','VoC四个固定候选 vs 全部15个对照；前沿是探索性样本混合',
        h.table(['目标','资源','VoC / 对照','节省','95%区间/可达性'],[
            [pct(r['target_accuracy']),labels[r['metric']],resource(r['metric'],r['voc_resource'])+' / '+resource(r['metric'],r['baseline_resource']),
             gap(r['saving_percent'],'%'),interval(r['saving_percent_interval'])]
            for r in a['equal_accuracy'] if r['target_accuracy'] in (.75,.8)
        ],[.6,.95,1.35,.7,1.4],tiny=True),
        image(FINAL/'figures/01-equal-accuracy.png'),
        h.text('省tokens、美元和时间可能分别由不同混合达到，不能拼成一个同时最优的策略。任意bootstrap抽样不可达时，保留该不可达性，不给出仅基于可达抽样的“无条件95%区间”。','small'),
        refs(FINAL/'analysis/ANALYSIS.json'))
    page('实验②：相同资源，准确率高多少','资源上限取预登记主设置与Fixed512的实测值；所有配置均保留',
        h.table(['上限来自','资源上限','VoC / 对照','准确率差','95%区间/可达性'],[
            ['主设置' if r['cap_reference']==direct['candidate'] else 'Fixed512',labels[r['metric']]+' '+resource(r['metric'],r['resource_cap']),
             pct(r['voc_accuracy'])+' / '+pct(r['baseline_accuracy']),gap(r['advantage_pp']),interval(r['advantage_pp_interval'])]
            for r in a['equal_budget']
        ],[.7,1.35,1.2,.7,1.05],tiny=True),
        image(FINAL/'figures/02-equal-resources.png'),
        h.text('“同tokens”指完整生成量不超过同一上限，不是仅比较名义思考额度。GPU费用与tokens并非一一对应；平均响应也不同于整批GPU占用。正pp代表VoC样本前沿更高，负pp同样保留。','small'),
        refs(FINAL/'analysis/ANALYSIS.json'))
    page('实验③：联合约束与关系','联合预算由线性规划求可达样本准确率；不把单一资源最优值拼接',
        h.table(['上限来自','同时成立的上限','VoC / 对照','准确率差'],[
            ['主设置' if r['cap_reference']==direct['candidate'] else 'Fixed512',
             '；'.join(labels[m]+' '+resource(m,v) for m,v in zip(r['metrics'],r['resource_caps'])),
             pct(r['voc_accuracy'])+' / '+pct(r['baseline_accuracy']),gap(r['advantage_pp'])]
            for r in a['joint_budget']
        ],[.8,2.1,1.3,.8],tiny=True),
        h.section('token和accuracy能否拟合共同关系'),
        image(transfer_root/'figures/frozen-curve-transfer.png'),
        h.text(f"前批64题曲线在打开新答案前冻结，本次不重新拟合。新9档中{transfer['supported_configurations']}档处于旧token支持范围；曲线预测RMSE为{val(transfer['curve_rmse_pp'])}pp，旧常数预测为{val(transfer['constant_rmse_pp'])}pp。仅作聚合档位预测诊断，不把共享题目的9点当作9个独立试验。",'small'),
        h.text('当前仅一种backbone，不能推导跨模型比例定律；候选token组1点、joint组3点不强拟合。所有节省使用原始均值。单批受控拟合和完整留配置误差另存CSV/JSON。','small'),
        refs(FINAL/'analysis/ANALYSIS.json',transfer_root/'TRANSFER.json',FINAL/'curve-fits/CURVE_FITS.json'))
    page('联合资源曲线：两个上限同时成立','左/中为两个固定策略集合，右为相同双上限下的准确率差',
        image(FINAL/'joint-surfaces/06-joint-token-time.png'),
        image(FINAL/'joint-surfaces/07-joint-gpu-time.png'),
        h.text('这里蓝线的值是可达样本准确率。横纵轴分别约束tokens/响应时间或GPU美元/响应时间；灰色不可达，右图可支持任一方。红路径同步缩放Fixed512两项上限求样本最优混合，不是新增策略或总体优势证明。','small'),
        h.text('网格只计算已测整批策略的期望混合，未新增观测或逐格显著性检验。下一页的蓝线则是token–accuracy坐标内的实测费用插值，两种图的坐标与等高量不同。','small'),
        refs(FINAL/'joint-surfaces/SURFACES.json',FINAL/'analysis/ANALYSIS.json'))
    page('实测费用等高线：只画有支持的部分','横轴完整生成tokens，纵轴准确率；蓝色为实测GPU美元插值',
        image(FINAL/'figures/03-measured-cost-support.png'),
        h.section('如何解读红线与蓝线'),
        h.text('19个点是真实配置测量，360×260网格只是插值分辨率。灰色区域超出数据支持，不外推；重合坐标仅在费用面构造时取最低实测费用，全部标记保留。红线为所有策略的样本token–accuracy前沿，允许经过baseline。'),
        h.text('红蓝交叉本身不证明最优。给定tokens、GPU美元或时间预算，最优是该固定策略集合内的约束解；是否可推广到新题，需独立确认和更多重复。等高线弯曲或直线都应由数据支持，不能为外观改变实验。','small'),
        refs(FINAL/'analysis/ANALYSIS.json',FINAL/'figures/FIGURE_PROVENANCE.json'))
    page('batch=8：tokens、响应与整批时间','单题更快，并不保证整批GPU占用按相同比例下降',
        image(FINAL/'batch-clocks/05-batch-clock-breakdown.png'),
        h.table(['策略','tokens/题','响应秒/题','整批秒','GPU美元/千题'],[
            ['Fixed512' if r['configuration_id']==direct['baseline'] else '主joint0.12',
             val(r['mean_full_generated_tokens']),val(r['mean_response_seconds']),val(r['batch_seconds']),val(r['gpu_usd_per_1000'],3)]
            for r in clocks['rows'] if r['configuration_id'] in (direct['baseline'],direct['candidate'])
        ],[1.25,.85,.9,.75,1.25],tiny=True),
        h.text(f"服务一致性：主策略与Fixed512有{joint_agreement['same_prefix']}/{n}题前缀完全一致，{joint_agreement['same_prefix_and_action']}题前缀及动作一致；其中{joint_agreement['correctness_discordant_same_prefix_action_seed']}题在相同前缀、动作及声明seed下仍出现对错差异。不能把同题改对/改错全部解释为动作因果效果。",'small'),
        h.text('条形图是同一账本的时钟恒等分解。整批减平均响应的差不直接归因于padding或调度；下一步应单独做受控调度实验。编码器、决策、工具与完成阶段开销保持计入。','small'),
        refs(FINAL/'batch-clocks/BATCH_CLOCKS.json',FINAL/'SERVING_AGREEMENT.json'))
    page('全部19个真实配置','完整表保留固定预算、置信度、旧控制器、accuracy-only和全部候选',
        h.table(['配置','正确数','tokens/题','GPU美元/千题','响应秒'],[
            [short(r['configuration_id'])+(' *' if r['configuration_id']==direct['candidate'] else ''),
             f"{round(r['accuracy']*n)}/{n}",val(r['full_generated_tokens']),val(1000*r['gpu_usd_per_query'],3),val(r['request_latency_mean_seconds'])]
            for r in a['points']
        ],[2.2,.55,.75,.85,.65],tiny=True),
        h.text('* 为提前锁定的确认主设置；其他候选是固定次要设置。对照均留在比较前沿。准确率差区间与全部候选直接对比见链接；样本相同正确数不等于总体等效。','small'),
        refs(FINAL/'analysis/measurements.csv',FINAL/'analysis/EXPLORATORY_CONTRASTS.json'))
    page('长尾复核：为什么平均更快却更贵','完整保留19配置的152个批次，没有删除慢请求或错误输出',
        image(FINAL/'tail-trace/08-per-block-tail.png'),
        h.text('主设置两个批次耗时101.89秒和99.60秒，最慢请求分别生成4480与4366个完整tokens，均答错；Fixed512对应批次为39.46与39.75秒。平均整批预测低估41.08%，而平均响应仅低估12.90%。'),
        h.text('应学习完整生成量的长尾风险，并在新训练侧上下文校准批次完成时间。仅提高token惩罚可能改变动作分配，不能保证整批费用下降。这些是后验诊断；同前缀/动作/seed也可能出现服务差异，不能据此分离唯一因果原因，更不能把删除慢样本后的均值当成优化。','small'),
        refs(FINAL/'tail-trace/TAIL_TRACE.json',FINAL/'FORECAST_CHECK.json',FINAL/'SERVING_AGREEMENT.json'))
    page('预算、证据与下一步','全部四个区间闭账；后续24页是原日期历史档案',
        h.table(['区间','计费规划增量USD','闭账累计USD'],[
            [name,val(r['closed_cumulative_conservative_planning_usd']-r['prior_closed_conservative_planning_usd'],5),val(r['closed_cumulative_conservative_planning_usd'],5)]
            for name,r in zip(['Dense Stop','三动作＋长标签','长标签恢复＋四动作','冻结独立确认'],allocations)
        ],[2.1,1.45,1.45],tiny=True),
        h.text(f'累计USD{total:.5f}低于80美元，保留停机/存储等保守规划余量。该数值依据provider运行区间、保护小时费率及阶段预留计算；不是Google发票或优惠券剩余额度。原两台停止VM的保留磁盘仍可能产生存储费。'),
        h.section('性能改进应针对什么'),
        h.text('第一，新增不同训练题的同前缀真实配对，分开估计纠错、误伤及其不确定性，减少在同一小样本上扫price。第二，按完整对照前沿预先设定同质量/同token门槛；未通过时保留负结果。第三，独立测量混合动作的批次完成时间，做调度/同动作成组的受控实验。最后再冻结一个主设置，在更大未用测试集确认。'),
        h.text(f"用完整实测速度规划，后续256新拟合题＋64题×19配置的小轮原型约{next_estimate['compute_scenarios'][0]['total_gpu_hours']:.1f} L4小时、{next_estimate['compute_scenarios'][0]['conservative_planning_usd']:.2f}美元；建议预留10-12美元。扩到512题×19配置约{next_estimate['compute_scenarios'][1]['conservative_planning_usd']:.2f}美元，建议预留22-25美元。均为下一轮估算，不启动新GPU，也不保证40%节省或+5pp。",'small'),
        h.section('可复核范围'),
        h.text(f'证据快照{commit[:12]}，分支panfeng-jiang。{blocks}个共同8题块、10,000次bootstrap；不可达抽样保留。所有源码、模型、正式输出、CSV与图均上传；基础模型为外部固定依赖。未忠实复现proposal两篇论文，不宣称击败它们。','small'),
        refs(FINAL/'AUDIT.json',FINAL/'MODEL_BACKUP_VERIFIED.json',FINAL/cleanup_name,'docs/TRAINING_HISTORY.md'))
    require(len(pages)==14,'Unexpected update page count')
    def header(c,doc):
        c.setFillColor(h.TEAL);c.rect(0,h.H-7,h.W,7,fill=1,stroke=0)
        c.setFont('CN',8);c.setFillColor(h.GREY);c.drawString(h.LEFT,h.H-32,'VoC | 2026-11-13研究更新')
        c.drawRightString(h.W-h.RIGHT,h.H-32,'panfeng-jiang · 证据'+commit[:8]);c.setStrokeColor(h.LIGHT);c.line(h.LEFT,31,h.W-h.RIGHT,31)
        c.setFont('CN',7.5);c.drawString(h.LEFT,18,'旧24页按原日期保留 · 新旧题集分开 · 无新云端工作')
        c.drawRightString(h.W-h.RIGHT,18,f'更新 {doc.page:02d} / {len(pages):02d}')
    TMP.mkdir(parents=True,exist_ok=True);intermediate=TMP/'nov13-update.pdf'
    doc=BaseDocTemplate(str(ROOT/intermediate),pagesize=h.A4,leftMargin=h.LEFT,rightMargin=h.RIGHT,topMargin=h.TOP,bottomMargin=h.BOTTOM)
    frame=Frame(h.LEFT,h.BOTTOM,h.CW,h.CH,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0,id='page')
    doc.addPageTemplates([PageTemplate(id='update',frames=[frame],onPage=header)])
    flow=[]
    for i,(title,items) in enumerate(pages):
        if i:flow.append(PageBreak())
        flow.append(h.PageBox(title,items))
    doc.build(flow)
    old_reader=PdfReader(ROOT/OLD);require(len(old_reader.pages)==24,'Historical archive page count changed')
    old_manifest=read(OLD.with_suffix('.sources.json'))
    require(sha256((ROOT/OLD).read_bytes()).hexdigest()==old_manifest['pdf_sha256'],'Historical PDF changed')
    writer=PdfWriter();writer.append(str(ROOT/intermediate),import_outline=False);writer.append(str(ROOT/OLD),import_outline=False)
    for i,(title,_) in enumerate(pages):writer.add_outline_item('更新 '+title,i)
    writer.add_outline_item('2026-11-12原24页历史档案',len(pages))
    writer.add_metadata({'/Title':'VoC 全阶段方法与结果总结 - 2026-11-13更新','/Author':'VoC Project / Panfeng Jiang branch',
        '/Subject':'Audited inference tradeoff experiments and preserved methods history'})
    with (ROOT/PDF).open('wb') as f:writer.write(f)
    result=PdfReader(ROOT/PDF);texts=[p.extract_text() for p in result.pages]
    require(len(texts)==38 and all(len(t)>100 and '\ufffd' not in t for t in texts),'Invalid merged report text/pages')
    for i,p in enumerate(old_reader.pages):
        require(result.pages[len(pages)+i].get_contents().get_data()==p.get_contents().get_data()
            and texts[len(pages)+i]==p.extract_text(),'Historical page content was altered')
    import reportlab,pypdf
    manifest=dict(title='VoC 全阶段方法与结果总结',as_of='2026-11-13',evidence_commit=commit,branch='panfeng-jiang',
        input_files=sources,pdf_sha256=sha256((ROOT/PDF).read_bytes()).hexdigest(),pages=38,update_pages=14,
        preserved_historical_pages=24,historical_page_streams_and_extracted_text_unchanged=True,
        historical_report_as_of='2026-11-12',cohorts_pooled=False,new_cloud_work=False,new_llm_inference=False,new_training=False,
        closed_cumulative_conservative_planning_usd=total,invoice_claim=False,original_disks_preserved=True,
        temporary_resources_deleted=deleted,cleanup_status=cleanup['status'],
        page_text_characters=[len(t) for t in texts],source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),python=sys.version,
        reportlab_version=reportlab.Version,pypdf_version=pypdf.__version__,
        font_sha256={p:sha256(Path(p).read_bytes()).hexdigest() for p in ('/Library/Fonts/Arial Unicode.ttf','/System/Library/Fonts/STHeiti Medium.ttc')},
        note='Render and visually inspect all14 update pages before delivery; historical24 pages retain their original date and page numbering.')
    (ROOT/MANIFEST).write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (ROOT/TMP/'extracted-text.txt').write_text('\n\n'.join(f'PAGE {i+1}\n{t}' for i,t in enumerate(texts)))
    print(json.dumps(dict(pdf=str(ROOT/PDF),pages=38,update_pages=14,manifest=str(ROOT/MANIFEST)),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evidence-commit',required=True);a=p.parse_args();build(a.evidence_commit)
