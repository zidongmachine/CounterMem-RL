"""Generate the comparison SVG directly from the released CSVs."""
import csv
from .catalog import ROOT, RESULTS

COLORS = ('#788996', '#006e68', '#9c4e20')


def summary(path):
    with path.open(encoding='utf-8') as stream:
        return {r['policy']:100*float(r['read']) for r in csv.DictReader(stream)}


def draw():
    main = summary(RESULTS/'summary.csv')
    extra = summary(RESULTS/'calibration'/'summary.csv')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 470" role="img" aria-labelledby="title desc">',
           '<title id="title">Exact reads by feature set and training objective</title>',
           '<desc id="desc">Scores average the same five seeded runs. Three bars in each group show lexical, hybrid and calibrated results.</desc>',
           '<rect width="1000" height="470" rx="16" fill="#f7fafb"/>',
           '<g font-family="Inter, Segoe UI, Arial, sans-serif" fill="#183349">']
    def label(x,y,text,size=15,weight=400,color='#183349',anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{text}</text>')
    label(26,35,'Exact reads by training objective',22,700)
    label(26,61,'5,311 retrieval requests per run  ·  5 seeds  ·  mean accuracy (%)',15,400,'#536b79')
    for x,name,c in zip((775,854,942),('Lexical','Hybrid','Calibrated'),COLORS):
        label(x,98,name,14,600,c,'middle')
    x0 = 175
    scale = 6.8
    for tick in (0,20,40,60,80):
        x = x0 + tick*scale
        label(x,98,str(tick),13,400,'#536b79','middle')
        svg.append(f'<path d="M{x} 108V409" stroke="#d1dfe5"/>')
    for i, (alg,title) in enumerate([('sft','SFT'),('rtg','Policy gradient'),('fixed','Fixed suffix'),('replan','Replan')]):
        y = 145 + i*76
        label(26,y+5,title,16,600)
        data = main['lex_'+alg], main['hybrid_'+alg], extra[alg]
        for j, (value,c,x) in enumerate(zip(data,COLORS,(775,854,942))):
            svg.append(f'<rect x="{x0}" y="{y-23+j*17}" width="{value*scale:.2f}" height="12" rx="3" fill="{c}"/>')
            label(x,y+5,f'{value:.2f}',16,600,c,'middle')
    x = x0 + main['qwen']*scale
    svg.append(f'<path d="M{x:.2f} 109V412" stroke="#182d48" stroke-width="1.5" stroke-dasharray="4 4"/>')
    label(x,436,f"Frozen Qwen3  {main['qwen']:.2f}%",14,600,'#182d48','middle')
    svg.append('</g></svg>')
    (ROOT/'figures'/'benchmark.svg').write_text('\n'.join(svg),encoding='utf-8')


if __name__ == '__main__':
    draw()
