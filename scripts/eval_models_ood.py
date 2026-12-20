"""Independent out-of-template evaluation of BrandPulse ML models (hand-written, non-template text)."""
import sys, os, json, warnings; warnings.filterwarnings("ignore")
os.environ.pop("GROQ_API_KEY", None)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "brandpulse"))
from sklearn.metrics import accuracy_score, f1_score, classification_report
from ml.classifiers import ClassifierRegistry
reg = ClassifierRegistry(use_llm_api=False)

sent = [
("positive","Honestly the best purchase I've made all year, battery lasts forever"),
("positive","Just got mine and I'm obsessed, the finish feels so premium"),
("positive","This tutorial saved me hours, thank you so much!!"),
("positive","Yaar ye toh next level nikla, totally worth it"),
("positive","Mast hai bhai, delivery bhi fast thi aur quality top"),
("positive","10/10 would recommend to anyone, customer support was lovely too"),
("positive","Wow this actually works, my skin has never looked better"),
("positive","Packaging is gorgeous and the taste is incredible"),
("negative","Arrived broken and support never replied. Never ordering again."),
("negative","The colour faded after one wash, such a rip off"),
("negative","Meh, nothing special and overpriced for what you get"),
("negative","Ye bilkul bekar nikla, paisa barbaad"),
("negative","App keeps crashing every time I open it, so frustrating"),
("negative","Ghatiya service, 3 baar complain kiya koi sunta hi nahi"),
("negative","Zero stars if I could. Fake product, looks nothing like the photos"),
("negative","I regret buying this, it gave me a rash"),
("neutral","Is this available in size M?"),
("neutral","Can you share the link to the video?"),
("neutral","Kya ye cash on delivery pe milega?"),
("neutral","Which camera do you use for filming?"),
("neutral","Posted on Tuesday at 6pm, tagging my sister"),
("neutral","How long does shipping usually take to Pune?"),
("neutral","First!"),
("neutral","Bhai price kitna hai"),
]
cat = [
("educational","3 things nobody tells you about retinol and how to start using it safely"),
("educational","How compound interest actually works, explained in 60 seconds"),
("educational","Step by step guide to setting up your first sourdough starter"),
("promotional","Flash sale! 40% off everything this weekend only, use code GLOW40"),
("promotional","Our new collection drops Friday, link in bio to shop now"),
("promotional","Buy one get one free on all protein bars, limited stock"),
("entertainment","POV: you open the fridge at 2am and everything is judging you"),
("entertainment","Rating my roommates' cooking, this got out of hand lol"),
("entertainment","Trying not to laugh challenge but it's my dog's reactions"),
("opinion_review","Unpopular opinion: this phone is overrated and here's why"),
("opinion_review","Honest review after 3 months of daily use, pros and cons"),
("opinion_review","I tested the viral serum so you don't have to, verdict inside"),
("personal_story","Quit my 9-5 last year and this is what happened next"),
("personal_story","The day I almost gave up on my business, a story"),
("personal_story","My grandmother taught me this recipe and I still cry making it"),
]
fmt = [
("unboxing","Unboxing the new phone, first impressions out of the box"),
("tutorial","How to do a smokey eye step by step for beginners"),
("comparison","iPhone vs Pixel, which camera wins? side by side test"),
("demonstration","Watch me use this blender to make a smoothie in real time"),
("talking_head_review","Sitting down to tell you what I think about this laptop"),
("reaction","Reacting to my first ever viral video, I can't believe it"),
("vlog_storytelling","Come with me for a day in my life in Bangalore"),
("other","New post"),
("unboxing","Opening the PR package that just arrived at my door"),
("comparison","Drugstore versus luxury foundation, which one is better"),
("tutorial","Learn to tie a saree in 5 easy steps"),
("vlog_storytelling","Weekend trip diaries, packing with me and road trip stories"),
]
out = {}
def run(name, data, fn0):
    fn=lambda t: fn0(t, domain="beauty_skincare")
    y=[d[0] for d in data]; p=[]; conf=[]
    for _, t in data:
        r = fn(t); p.append(r.get("label")); conf.append(r.get("confidence"))
    out[name]=dict(n=len(y), acc=round(accuracy_score(y,p),3), macro_f1=round(f1_score(y,p,average="macro"),3))
    print(f"\n=== {name} n={len(y)} acc={out[name]['acc']} macroF1={out[name]['macro_f1']}")
    print(classification_report(y,p,zero_division=0))
    wrong=[(t,a,b,c) for (a,t),b,c in zip(data,p,conf) if a!=b]
    for w in wrong[:8]: print("  MISS:",w)
r=reg.predict_sentiment("test",domain="tech_gadgets"); print("sample:", r)
run("sentiment",sent,reg.predict_sentiment)
run("category",cat,reg.predict_category)
run("format",fmt,reg.predict_format)
json.dump(out,open("ood_results.json","w"),indent=1)
