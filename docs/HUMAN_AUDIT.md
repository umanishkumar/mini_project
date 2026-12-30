# Human Audit Queue (30% Random Sample)

> **Status:** AI-labelled (`annotator_1 = ai-antigravity`); awaiting second-annotator human audit (`0/60` audited so far, Cohen's kappa = pending).
> Do **not** describe these rows as "human-verified" until the human audit is completed and Cohen's kappa is computed.

## Instructions for Human Auditor
1. Fill in your label in the `Human Label` column (do not copy the AI label before deciding).
2. After completing the audit, run `python scripts/label_tool.py` (or compute `sklearn.metrics.cohen_kappa_score`) to record the final `AI-labelled, human-audited (n=..., kappa=...)` metric.

## 1. Real Posts Sample (`data/gold/real_posts.csv` — 30 / 100 items)

| ID | Domain | Text (Caption) | AI Label (`category` / `format`) | Human Label (`category` / `format`) |
| :--- | :--- | :--- | :--- | :--- |
| `ig_4050280436742957546` | `food_beverage` | থেকে বাস্তব ঘটনা না এই আইডি দিয়ে তৈরি করা হয়েছে#### | `entertainment` / `other` | |
| `ig_4000614646024421762` | `fitness_wellness` | DON’T TELL YOUR DREAMS 🖤🤫 SAVE and remember it 💪 Work in silence and they’ll come true ✨ ——— NON RACCONTARE I TUOI SOGNI 🖤🤫 Tienili per te 💪 Lavora in silenzio e si avvereranno ✨ # | `entertainment` / `other` | |
| `ig_4023851430185273544` | `food_beverage` | Follow me for more recipes like these.🫶🏽 #usa #wellness #recipes #healthyrecipe #simplerecipe | `educational` / `tutorial` | |
| `ig_4053622179324479519` | `other` | Get my COOKBOOK here👇 https://kaitoskitchen.com | `promotional` / `other` | |
| `ig_4033651372486116301` | `tech_gadgets` | #vivov80 #explorepage✨ #fypppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppppp #android #3500 | `entertainment` / `other` | |
| `ig_4045961057079722926` | `fashion_apparel` | How to Wear White in Winter: Chic Styling Do’s and Don’ts ✨✨ | `educational` / `tutorial` | |
| `ig_4053365750446036200` | `other` | We keep our word. Every week, NOISSEY drops fresh, one-of-a-kind pieces made just for you. Always on time, always bringing something different to the fam. 🖤 🔍: New in #noissey_offi | `promotional` / `other` | |
| `ig_4055970304818546455` | `tech_gadgets` | launching nintendo pswitch 2 interface on my browser 🔥 #nintendoswitch #playgames #console | `entertainment` / `demonstration` | |
| `ig_4054662339124030322` | `fashion_apparel` | Follow and Comment "saree" for Link in DM. @flipkart #saree #fashion #ethnicwear #sareelove #shopping | `promotional` / `other` | |
| `ig_4042584165541244044` | `fitness_wellness` | Vücudun sürekli gerginse bu 16 hareketi mutlaka dene! 🧘♀️ Uzun süre oturmak, hareketsizlik, stres ve yanlış duruş alışkanlıkları kaslarda gerginliğe ve hareket kısıtlılığına neden  | `educational` / `tutorial` | |
| `ig_4020033336700898680` | `food_beverage` | barista outfit check ✦✦✦ #baristadaily #barista #saturdaysnyc #coffee #cafe | `entertainment` / `other` | |
| `ig_4041824988757726320` | `tech_gadgets` | December 2026 mein naya phone lene ka plan hai? Ruk jao! Ye 10 phones aa rahe hain — har phone pe seedha verdict: lo, wait karo ya skip. 10. Samsung Galaxy A18 5G 9. Moto G47 Power | `opinion_review` / `comparison` | |
| `ig_4049676239220355526` | `food_beverage` | 너무너무 내 취향이었던 소요하우스 . . 𝄞⸝⸝꙳ 머랭 콕콕 올라가있는 초코라떼도 넘 맛있고 •••⛧ 비주얼이 너무 예뻤던 초코바나나케이크 . . 다음엔 딸기케이크를 먹으러와야디 🍓🎶 #소요하우스 @soyohouse • 서울 서대문구 신촌로1길 7 1층 • 12:00 - 22:00 / 수목 : 12:00 - 19:00 | `opinion_review` / `vlog_storytelling` | |
| `ig_4020222486075038504` | `beauty_skincare` | Follow & comment for links✨ #fyp #trending #skincareroutine #glowingskin #viralreels | `promotional` / `other` | |
| `ig_3954103349325083795` | `other` | Glow, nourish, and hydrate—naturally! 🌿💛 Give your skin the care it deserves with Multani Sandalwood & Kesar Moisturiser. Infused with the goodness of Sandalwood and Kesar, this li | `promotional` / `other` | |
| `ig_4052287114375293444` | `fashion_apparel` | casual today . . . #streetstyle #ootd #relaxing #sunny #instagood #cozy #comfy | `personal_story` / `other` | |
| `ig_4055402828638914950` | `other` | Ronaldo sad 😔 Daily on Cartoon Network. You can enjoy the movie digitally. Blu-ray & DV #SPRINKLES | `entertainment` / `other` | |
| `ig_4003167361894062131` | `food_beverage` | #music #party #cafe #dance | `entertainment` / `other` | |
| `ig_4046163519050658108` | `tech_gadgets` | How I love this collection omg 🐆🎀 #leoparhellokitty #haul #cozylife #asmr #cutestuffs | `opinion_review` / `unboxing` | |
| `ig_4047684241289920562` | `other` | Yoga practice for beginners 🤎 hold/rep. each flow/asana for 5 breaths/times #yoga#yogaforbegginers#yogafüranfänger#everydayyoga#yogaflow | `educational` / `demonstration` | |
| `ig_4002787434985704039` | `tech_gadgets` | This Smartwatch Has 8GB RAM + 128GB Storage! 🤯 #AndroidSmartwatch #H800 #5gsmartwatch #gadgetspakistan #codpakistan | `promotional` / `demonstration` | |
| `ig_4027376495602321372` | `beauty_skincare` | adding another lip stain to my collection 🪷 NYX Lip Lingerie shade: 06 Up To No Good @nyxcosmetics | `opinion_review` / `demonstration` | |
| `ig_4037176270741802758` | `tech_gadgets` | She built her dream setup and then added this 💜🏎️ Click your PS5 controller into the Jason Drive wheel, stick it to the table and cruise Vice City like it’s yours. 10 seconds to se | `promotional` / `demonstration` | |
| `ig_4056272097155805564` | `fashion_apparel` | 갑자기 왜 이렇게 추워졌을까요 🤧 다들 따뜻하게 입고 다니세요🧣 착장 정보 궁금하면 ‘❤️’남겨주세요..❤️ #outfit #ootd #데일리룩 #dailylook #직장인 | `promotional` / `other` | |
| `ig_4047536782271540799` | `tech_gadgets` | Unleash your gaming power with the Lenovo Legion Pro 5! Powered by Intel® CoreTM Ultra 9 275HX and NVIDIA® GeForce RTXTM 5060, experience incredible performance, stunning visuals,  | `promotional` / `other` | |
| `ig_4043898029239296727` | `tech_gadgets` | Switch up your listening style with this multi‐style earbuds set 🎧! It comes with both in‐ear and open clip‐on earpieces in one case. Enjoy clear sound, stable Bluetooth connection | `promotional` / `other` | |
| `ig_4033464305201437619` | `food_beverage` | Comment “GUT” and I’ll send it to you! #healthylifestyle #healthyrecipes #syntheticperformer #wyoming #usa | `promotional` / `other` | |
| `ig_4002199710392993821` | `food_beverage` | Click the link in my bio to get my ebook #health #usa #food #recipe #recipes | `promotional` / `other` | |
| `ig_4046386140050646529` | `tech_gadgets` | So, what color did everyone get? 🩷 #skylrk #justinbieber #earbuds #pinkearbuds #powerbank | `entertainment` / `other` | |
| `ig_4003974125861000931` | `beauty_skincare` | Body glow routine 🫧🌸 Một buổi bodycare với tẩy da chết + dưỡng ẩm để da trông mềm mịn, căng bóng và đều màu hơn theo thời gian ✨💗 #BodyCare #SkincareRoutine #SelfCare #GlowingSkin  | `educational` / `tutorial` | |

## 2. Real Hooks Sample (`data/gold/real_hooks.csv` — 30 / 100 items)

| ID | Domain | Text (Hook) | AI Label (`hook_type`) | Human Label (`hook_type`) |
| :--- | :--- | :--- | :--- | :--- |
| `ig_4052287114375293444_hook` | `fashion_apparel` | casual today . | `other` | |
| `ig_4012872934752574687_hook` | `fitness_wellness` | Kaydet ve bir sonraki sırt antrenmanında dene! | `other` | |
| `ig_4037176270741802758_hook` | `tech_gadgets` | She built her dream setup and then added this 💜🏎️ Click your PS5 controller into the Jason Drive wheel, stick it to the table | `story` | |
| `ig_4020222486075038504_hook` | `beauty_skincare` | Follow & comment for links✨ #fyp #trending #skincareroutine #glowingskin #viralreels | `other` | |
| `ig_4003508954561185400_hook` | `fashion_apparel` | 🧸🎟️💞🤍💋🫡 #streetwear #viral #inspo #fashion | `other` | |
| `ig_4056309455063951868_hook` | `tech_gadgets` | Nothing Phone 3 Review 📱 Triple 50MP Camera, AMOLED Display aur Alag Design! | `other` | |
| `ig_4025173534367632248_hook` | `fashion_apparel` | What's app DM ✅ What's app Us 9509042559 For Price & Booking Pure Chinon Suit With Beautiful Neck Design & Placement Printing | `other` | |
| `ig_4003167361894062131_hook` | `food_beverage` | #music #party #cafe #dance | `other` | |
| `ig_4049645254372573209_hook` | `tech_gadgets` | Earrings samjhe kya? | `question` | |
| `ig_4054662339124030322_hook` | `fashion_apparel` | Follow and Comment "saree" for Link in DM. | `other` | |
| `ig_4041824988757726320_hook` | `tech_gadgets` | December 2026 mein naya phone lene ka plan hai? | `question` | |
| `ig_4001988311375567908_hook` | `beauty_skincare` | highly requested skincare routine ( ˶ᴗ ˬᴗ˶) 我早上的保養流程( ˶ᴗ ˬᴗ˶) products/ 使用的保養品: @iunik_official beta glucan lacto barrier mil | `how_to` | |
| `ig_4033280925708346364_hook` | `beauty_skincare` | ad have you ever seen a lip stain like this?! | `question` | |
| `ig_4027914339307542428_hook` | `food_beverage` | 🍝 Creamy Salmon Broccoli Pasta – Made with Just a Few Ingredients! | `how_to` | |
| `ig_4035620215034567946_hook` | `fitness_wellness` | Sometimes eating better starts with keeping things simple. | `bold_claim` | |
| `ig_4042470491326502941_hook` | `tech_gadgets` | 🔥⌚️Hidden Pop-Up Camera 5G Smartwatch 👀📸 #instareels #trendingreels #shorts #viralreels #smartwatches | `curiosity_teaser` | |
| `ig_4019509211405250299_hook` | `food_beverage` | #usa #recipe | `other` | |
| `ig_4055617057750648971_hook` | `tech_gadgets` | チーム全員に「放置してる」と思われてた😎 ずっと動かず、じっと息を潜めて待ってたら ここぞのタイミングで一気に反撃! | `story` | |
| `ig_4056726164575531570_hook` | `other` | Strength + Pilates combo full-body workout 🤍 This is a circuit, which means we do every movement for 50 seconds each for 4 ro | `how_to` | |
| `ig_3921863722653966994_hook` | `fitness_wellness` | No te pongas al último. | `bold_claim` | |
| `ig_4031177094044808809_hook` | `food_beverage` | Go straight to the link in my Bio for my New E-Book and Follow me for more simple recipes just like this one !🫶🏾 #usa #health | `other` | |
| `ig_4055210509499888607_hook` | `other` | Preguntas rápidas con @bengzengof “el chino” #oaxaca #hype #parati #mariadetodoslosangeles #streetwear | `other` | |
| `ig_4055402828638914950_hook` | `other` | Ronaldo sad 😔 Daily on Cartoon Network. | `other` | |
| `ig_4053365750446036200_hook` | `other` | We keep our word. | `bold_claim` | |
| `ig_4017639572494200420_hook` | `fashion_apparel` | 🙏🏼 LINK IN BIO TO GET THESE CLOTHES ⭐️ . | `other` | |
| `ig_4049742284672395611_hook` | `other` | 🔥 Blackview WAVE 10 – New WAVE, New Era! | `bold_claim` | |
| `ig_4043973267185663117_hook` | `fashion_apparel` | FOLLOW @thrifted.by.ali.square #thrift #thealisquare | `other` | |
| `ig_4027312354756390212_hook` | `beauty_skincare` | 샵에서 배워온 스파츌라 스킬🫶🏻 제일 쉬운 방법 저장하고 따라해보세요!! | `how_to` | |
| `ig_3955659970304093777_hook` | `fitness_wellness` | More 🔥 workouts are waiting for you in my pinned “For You” Highlights. | `other` | |
| `ig_4056289880130049240_hook` | `other` | 🔥 MSI Thin 15 \| قوة الألعاب والأداء في جهاز واحد تبحث عن لابتوب جديد للألعاب والتصميم والمونتاج؟ 🎮 معالج Intel Core i5 الجيل | `question` | |
