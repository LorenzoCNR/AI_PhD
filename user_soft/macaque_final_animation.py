"""Synchronized measured hand position and frozen latent embeddings; no encoder fitting."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

from cebra_replica.monkey.monkey_matched import matched
from cebra_replica.monkey.figure3_style import DIRECTION_COLORS
from user_soft.monkey_data import load_test_for_export
from user_soft.macaque_final_timecourse import ROOT, OUT


def build():
    manifest=json.loads((ROOT/'results/figura_3/verifica_e_tracce/FIGURE_3I_TIME_100MS_MANIFEST.json').read_text(encoding='utf-8-sig'))
    direction,trial=manifest['displayed_trials'][0]
    rows=load_test_for_export(ROOT,'active')
    ix=np.flatnonzero((rows.trial_id==trial)&rows.valid_mask)
    ix=ix[np.argsort(rows.time_id[ix])]
    times=rows.time_id[ix]
    np.testing.assert_array_equal(times,np.arange(5,596))
    assert np.all(rows.direction[ix]==direction)
    ids=rows.source_id[ix]
    values={'Observed hand':rows.position_xy[ix].astype(float)}
    for label,case,lag in (('CEBRA Time 10 ms','cebra_time',10),('CEBRA Time 100 ms','cebra_time',100),
        ('Soft Transformer Time 10 ms Reduced','sampled',10),('Soft Transformer Time 100 ms Reduced','sampled',100),
        ('Soft Transformer Time 100 ms','full',100)):
        with np.load(OUT/'embedding_cache'/f'{case}_{lag}_seed_42.npz',allow_pickle=False) as archive:
            all_ids=archive['test_ids'];order=np.argsort(all_ids)
            index=order[np.searchsorted(all_ids[order],ids)]
            np.testing.assert_array_equal(all_ids[index],ids)
            values[label]=archive['test_z'][index,:2].astype(float)
    arrays,sources,_=matched('direction',4,42,'test')
    for method in ('CEBRA','Soft CNN','Soft Transformer'):
        a=arrays[method]
        mask=a['trial_id']==trial
        order=np.argsort(a['time_id'][mask]);ts=a['time_id'][mask][order]
        np.testing.assert_array_equal(ts,times)
        values[method+' Direction']=a['embedding_raw'][mask][order,:2].astype(float)
    return int(direction),int(trial),times,values,sources


def plot_axes(ax,label,xy,color,now):
    lo=xy.min(0);hi=xy.max(0);span=max(float((hi-lo).max()),1.e-6);mid=(lo+hi)/2
    ax.set(xlim=(mid[0]-.58*span,mid[0]+.58*span),ylim=(mid[1]-.58*span,mid[1]+.58*span),
        title=label,aspect='equal')
    ax.spines[['top','right']].set_visible(False)
    ax.plot(xy[:,0],xy[:,1],color=color,lw=1,alpha=.16)
    ax.scatter(*xy[0],marker='o',color=color,s=32,zorder=4)
    ax.scatter(*xy[-1],marker='s',color=color,s=38,zorder=4)
    ax.scatter(*xy[95],marker='^',color=color,s=34,zorder=4)
    line,=ax.plot([],[],color=color,lw=2)
    point,=ax.plot([],[],marker='o',color='black',ms=4)
    line.set_data(xy[:now+1,0],xy[:now+1,1]);point.set_data([xy[now,0]],[xy[now,1]])
    if now>3:
        ax.annotate('',xy=xy[now],xytext=xy[max(0,now-8)],
            arrowprops=dict(arrowstyle='->',color=color,lw=1.5))
    ax.set_xlabel('X (cm)' if label=='Observed hand' else 'Latent coordinate 1')
    ax.set_ylabel('Y (cm)' if label=='Observed hand' else 'Latent coordinate 2')
    return line,point


def static_and_movie(direction,trial,times,values):
    chosen=('Observed hand','CEBRA Time 100 ms','Soft CNN Direction',
            'Soft Transformer Time 100 ms','Soft Transformer Time 100 ms Reduced')
    color=DIRECTION_COLORS[direction]
    fig,axes=plt.subplots(1,len(chosen),figsize=(17,4.1),layout='constrained')
    now=295 # common time_id 300, +200 ms; fixed in advance, not selected by performance
    for ax,label in zip(axes,chosen):
        plot_axes(ax,label,values[label],color,now)
    fig.suptitle(f'Same trial, +200 ms after movement onset; direction {direction*45}°')
    handles=[Line2D([0],[0],marker='o',color='black',linestyle='',label='Start'),
        Line2D([0],[0],marker='s',color='black',linestyle='',label='End'),
        Line2D([0],[0],marker='^',color='black',linestyle='',label='Movement onset'),
        Line2D([0],[0],color='black',label='Arrow: time direction')]
    fig.legend(handles=handles,ncols=4,loc='outside lower center',frameon=False)
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'LATENT_SYNC_STATIC.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

    fig,axes=plt.subplots(1,len(chosen),figsize=(16,4.1),layout='constrained')
    lines=[];points=[];arrows=[]
    for ax,label in zip(axes,chosen):
        line,point=plot_axes(ax,label,values[label],color,0)
        arrow=ax.annotate('',xy=values[label][0],xytext=values[label][0],
                          arrowprops=dict(arrowstyle='->',color=color,lw=1.4))
        lines.append(line);points.append(point);arrows.append(arrow)
    title=fig.suptitle('')
    fig.legend(handles=handles,ncols=4,loc='outside lower center',frameon=False)
    def update(index):
        for label,line,point,arrow in zip(chosen,lines,points,arrows):
            xy=values[label]
            line.set_data(xy[:index+1,0],xy[:index+1,1])
            point.set_data([xy[index,0]],[xy[index,1]])
            arrow.xy=xy[index];arrow.set_position(xy[max(0,index-8)])
        title.set_text(f'Trial {trial} · direction {direction*45}° · {times[index]-100:+d} ms from movement onset')
        return (*lines,*points,*arrows,title)
    steps=np.unique(np.r_[np.arange(0,len(times),10),len(times)-1])
    movie=FuncAnimation(fig,update,frames=steps,interval=80,blit=False)
    movie.save(OUT/'LATENT_SYNC.gif',writer=PillowWriter(fps=12),dpi=85)
    plt.close(fig)


def html(direction,trial,times,values):
    payload=json.dumps(dict(direction=direction,trial=trial,times=(times-100).tolist(),
        values={k:np.round(v,6).tolist() for k,v in values.items()}),separators=(',',':'))
    template=r'''<!doctype html><meta charset="utf-8"><title>Observed hand and neural embedding</title>
<style>body{font:16px sans-serif;max-width:1000px;margin:2em auto;color:#183045}canvas{border:1px solid #d5dce2;margin:8px}button,select{font-size:16px;margin:4px}</style>
<h2>Observed hand and neural embedding</h2><p>Trial <span id="trial"></span>; direction <span id="dir"></span>°. Same time bin in both panels. Latent panels use the first two coordinates of 4D embeddings; axes are arbitrary and not physical space.</p>
<label>Neural method: <select id="method"></select></label><button id="play">Play / pause</button><input id="frame" type="range" min="0" max="590" value="95" style="width:45%"><span id="time"></span>
<div><canvas id="physical" width="450" height="450"></canvas><canvas id="latent" width="450" height="450"></canvas></div>
<p>Circle: start of displayed interval; square: end; triangle: movement onset; black dot: current time; arrow: time direction. The hand is reconstructed from measured coordinates, not video footage.</p>
<script>const D=__PAYLOAD__;const keys=Object.keys(D.values).filter(x=>x!=='Observed hand');const s=document.querySelector('#method');keys.forEach(k=>{const o=document.createElement('option');o.textContent=k;s.append(o)});s.value='Soft Transformer Time 100 ms';document.querySelector('#trial').textContent=D.trial;document.querySelector('#dir').textContent=D.direction*45;
let play=false;const slider=document.querySelector('#frame');document.querySelector('#play').onclick=()=>play=!play;
function render(id,xy,i,label){const c=document.querySelector(id),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);ctx.fillStyle='#183045';ctx.font='16px sans-serif';ctx.fillText(label,15,22);let xs=xy.map(p=>p[0]),ys=xy.map(p=>p[1]),xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys),r=Math.max(xmax-xmin,ymax-ymin)*1.15||1,cx=(xmin+xmax)/2,cy=(ymin+ymax)/2;const p=k=>[225+(xy[k][0]-cx)*380/r,225-(xy[k][1]-cy)*380/r];ctx.strokeStyle='#e3e7ed';ctx.beginPath();for(let j=0;j<xy.length;j++){let v=p(j);j?ctx.lineTo(...v):ctx.moveTo(...v)}ctx.stroke();ctx.strokeStyle='#c3392e';ctx.lineWidth=2;ctx.beginPath();for(let j=0;j<=i;j++){let v=p(j);j?ctx.lineTo(...v):ctx.moveTo(...v)}ctx.stroke();function marker(k,shape,color){let [x,y]=p(k);ctx.fillStyle=color;ctx.beginPath();if(shape==='circle')ctx.arc(x,y,5,0,Math.PI*2);if(shape==='square')ctx.rect(x-5,y-5,10,10);if(shape==='triangle'){ctx.moveTo(x,y-6);ctx.lineTo(x-6,y+5);ctx.lineTo(x+6,y+5);ctx.closePath()}ctx.fill()}marker(0,'circle','#c3392e');marker(590,'square','#c3392e');marker(95,'triangle','#c3392e');marker(i,'circle','#111');if(i>4){let a=p(i-6),b=p(i),theta=Math.atan2(b[1]-a[1],b[0]-a[0]);ctx.strokeStyle='#c3392e';ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.lineTo(b[0]-9*Math.cos(theta-.5),b[1]-9*Math.sin(theta-.5));ctx.moveTo(...b);ctx.lineTo(b[0]-9*Math.cos(theta+.5),b[1]-9*Math.sin(theta+.5));ctx.stroke()}}
function draw(){let i=+slider.value;document.querySelector('#time').textContent=(D.times[i]>=0?'+':'')+D.times[i]+' ms';render('#physical',D.values['Observed hand'],i,'Observed hand · cm');render('#latent',D.values[s.value],i,s.value)}slider.oninput=draw;s.onchange=draw;setInterval(()=>{if(play){slider.value=(+slider.value+5)%591;draw()}},50);draw();</script>'''
    (OUT/'LATENT_SYNC.html').write_text(template.replace('__PAYLOAD__',payload),encoding='utf-8')


def main():
    direction,trial,times,values,sources=build()
    static_and_movie(direction,trial,times,values)
    html(direction,trial,times,values)
    (OUT/'LATENT_SYNC_PROVENANCE.json').write_text(json.dumps(dict(seed=42,trial_id=trial,
        direction=direction,time_ids=[int(times[0]),int(times[-1])],onset_bin=100,
        method='first two coordinates of frozen 4D embeddings; no rotation, fit or new smoothing',
        physical='observed measured hand coordinates, no video footage',
        markers='circle first displayed time; square last displayed time; triangle movement onset; arrow progression',
        methods=list(values),behavior_sources=sources),indent=2),encoding='utf-8')
    print('Synchronized static, GIF and HTML complete',flush=True)


if __name__=='__main__':
    main()
