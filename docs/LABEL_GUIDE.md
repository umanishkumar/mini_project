# BrandPulse Phase 2 Label Guide

This guide defines every class for **Sentiment (Comments)**, **Content Category (Purpose)**, and **Content Format (Presentation)** with 5 concrete examples per class. All team annotators and LLM pre-labellers must follow these definitions.

---

## 1. Sentiment (Comments)

### `positive`
Definition: Comment expresses satisfaction, praise, excitement, gratitude, or intent to buy/recommend (English or Hinglish).
Examples:
1. "Loved this vitamin C serum, works super smoothly in daily use!"
2. "Bahut badhiya smartphone hai, ekdum mast kaam karta hai!"
3. "Best budget earbuds I bought this year, totally worth every rupee."
4. "Shandaar sunscreen review, mujhe bahut pasand aaya."
5. "Clean design and great value on this cotton kurta."

### `negative`
Definition: Comment expresses disappointment, frustration, defect report, or warning not to buy (English or Hinglish).
Examples:
1. "Disappointed with this smartwatch, total waste of money."
2. "Ekdum bekaar haircare oil hai, paise barbaad ho gaye."
3. "Terrible battery and cheap build on this gaming laptop."
4. "Bakwas quality, do din mein hi kharab ho gaya."
5. "Overpriced moisturizer with zero improvement, avoid buying."

### `neutral`
Definition: Comment asks a factual question, requests a link/price, or makes a neutral observation without clear praise or criticism.
Examples:
1. "What is the price of this gaming laptop in India right now?"
2. "Bhai is sunscreen ka price kitna hai abhi?"
3. "Does this wireless earbud come with a warranty or replacement?"
4. "Is kurta ka link comment mein de do please."
5. "Watching this protein bowl breakdown before deciding to try it."

---

## 2. Content Category = PURPOSE (Post Captions)

### `educational`
Definition: Teaches a skill, explains a concept, shares how-to steps, or gives actionable tips.
Examples:
1. "How to layer vitamin C serum and mineral sunscreen without pilling."
2. "3 beginner strength training form mistakes and how to fix them."
3. "Step-by-step guide to choosing a budget smartphone camera under 20k."
4. "5-minute desk mobility stretches for busy professionals."
5. "Learn how to brew smooth cold brew coffee at home in 4 steps."

### `promotional`
Definition: Announces a product launch, sale, discount, limited-time offer, or direct purchase CTA.
Examples:
1. "Flat 25% off our festive handloom kurta collection this weekend only!"
2. "New launch alert: our ultra-lightweight gaming mouse is live now."
3. "Grab the barrier repair serum combo before stock runs out."
4. "Use code PULSE20 at checkout for free shipping on protein bars."
5. "Limited-edition streetwear drop now available in all sizes."

### `entertainment`
Definition: Humour, memes, relatable POVs, challenges, or light-hearted engagement without a tutorial or pitch.
Examples:
1. "POV: You said 'just one more set' 40 minutes ago at the gym."
2. "Wait for the plot twist when my friend tries spicy street chaat."
3. "Relatable college OOTD struggle every Monday morning."
4. "When your earbuds battery dies right before the beat drops."
5. "Trying viral cafe latte art trends and failing hilariously."

### `opinion_review`
Definition: Evaluates a product, service, or trend with pros/cons, ratings, or a personal verdict.
Examples:
1. "Honest 30-day review: is this budget smartphone actually worth the hype?"
2. "Pros and cons after testing this matte lip tint every single day."
3. "My unfiltered verdict on the new mid-range gaming laptop."
4. "Tested 4 mineral sunscreens in humid weather — here is the winner."
5. "Cafe review: is this specialty pour-over worth Rs. 350?"

### `personal_story`
Definition: Shares a founder/creator journey, behind-the-scenes story, or personal transformation.
Examples:
1. "How switching to a 20-minute morning yoga flow changed my routine."
2. "Behind the scenes of why we built our skincare brand from scratch."
3. "My personal fitness journey after failing my first 5K run."
4. "Why I started thrifting my entire college wardrobe two years ago."
5. "From home kitchen experiments to opening our neighborhood cafe."

---

## 3. Content Format = PRESENTATION (Post Captions + Media Type)

### `unboxing`
Definition: Opens a package or reveals product contents/accessories for the first time.
Examples:
1. "First look unboxing the new budget smartphone straight out of the box."
2. "What is inside the package? Full gaming gear unboxing experience."
3. "Unboxing our festive ethnic wear parcel and checking fabric quality."
4. "Fresh skincare PR box unboxing with first impressions."
5. "Unpacking my new home gym resistance bands kit."

### `tutorial`
Definition: Structured step-by-step walkthrough teaching the viewer how to do something.
Examples:
1. "Step-by-step tutorial on setting up your new AMOLED smartwatch."
2. "Beginner soft glam makeup tutorial in 3 easy steps."
3. "How to drape a handloom saree in under 2 minutes — full tutorial."
4. "15-minute high-protein paneer bowl recipe tutorial."
5. "Proper barbell squat form tutorial for gym beginners."

### `comparison`
Definition: Side-by-side evaluation of two or more products, options, or methods.
Examples:
1. "Side-by-side comparison: budget earbuds vs flagship ANC earbuds."
2. "Mineral sunscreen vs chemical sunscreen on oily skin."
3. "Streetwear cargo pants vs relaxed denim — which fits better?"
4. "Home-cooked chaat vs street food chaat calorie comparison."
5. "Home workout vs gym strength training for beginners."

### `demonstration`
Definition: Live, real-world test or close-up showing a product or technique in action.
Examples:
1. "Live real-world demonstration testing smartphone low-light camera outdoors."
2. "Close-up demo showing zero white cast after applying mineral sunscreen."
3. "Testing gaming laptop thermals during a 1-hour FPS benchmark."
4. "Real-time demo of our anti-frizz haircare serum on damp hair."
5. "Live pour-over coffee extraction demo at our brew bar."

### `talking_head_review`
Definition: Creator speaks directly to camera sharing a verdict, commentary, or review.
Examples:
1. "Sitting down to share my honest talking-head review of these earbuds."
2. "Direct to camera verdict after two weeks with this barrier moisturizer."
3. "Let's talk about why budget thrift fashion is taking over campuses."
4. "My straight-to-camera thoughts on high-protein meal prep."
5. "Honest chat on strength training recovery and sleep habits."

### `reaction`
Definition: Creator reacts to a viral clip, trend, comment, or trying something for the first time.
Examples:
1. "Reacting to viral skincare hacks and testing if they actually work."
2. "My live reaction trying this super-spicy street food for the first time."
3. "Reacting to viewers' budget smartphone setups under 30k."
4. "First reaction trying viral ethnic fusion outfit ideas."
5. "Fitness coach reacts to trending 30-day home workout challenges."

### `vlog_storytelling`
Definition: Day-in-the-life, travel, or narrative sequence following events over time.
Examples:
1. "Day in my life vlog featuring my morning skincare and cafe routine."
2. "Weekend storytelling vlog testing this action camera on a road trip."
3. "Come thrift shopping with me in Bangalore — full fashion vlog."
4. "A full day of high-protein home cooking and meal prep vlog."
5. "Morning to night fitness & yoga retreat vlog."

### `showcase_promo` *(proposed split from GOLD_SET_PLAN.md — enabled via `brandpulse/config/labels.yaml`)*
Definition: Static or simple visual product showcase, new drop, price/offer banner, sale announcement, or catalog post with no tutorial or deep review.
Examples:
1. "New drop live now: check out our matte ceramic mug in four pastel shades."
2. "Flat 30% off all winter jackets this weekend — swipe to see sizes."
3. "Meet the updated 2026 travel pouch now back in stock in black and olive."
4. "Festive gift box showcase: everything included in our Rs. 1,499 hamper."
5. "Buy 2 lip tints, get 1 free — offer ends Sunday midnight."

### `other`
Definition: Announcements, Q&A threads, or formats that do not fit the 8 categories above.
Examples:
1. "Quick photo carousel update about restock availability."
2. "Community Q&A thread: drop your skincare questions below."
3. "Weekend store timings and location pin for our cafe."
4. "Poll: which colorway should we launch next?"
5. "Thank you for 50k community members!"

---

## 4. Hook Type (First Line / First Sentence of Caption, Max 125 Chars)

### `question`
Definition: Opens with a direct question to spark curiosity or self-reflection.
Examples:
1. "Are you still washing your face with hot water every morning?"
2. "Which budget phone actually survives a full rainy commute?"
3. "Why do most protein bars taste like chalk after two bites?"
4. "Have you ever wondered how cafes get that silky microfoam?"
5. "What is the one skincare step you always skip on busy days?"

### `bold_claim`
Definition: Makes a strong, contrarian, or high-conviction statement upfront.
Examples:
1. "Stop buying expensive serums until you fix your barrier first."
2. "This Rs. 999 earbud beats flagship noise cancelling in traffic."
3. "Ninety percent of home workouts fail because of this one mistake."
4. "Sugar-free snacks do not have to taste like cardboard anymore."
5. "Linen is the only fabric you need for humid Indian summers."

### `story`
Definition: Begins with a personal narrative, moment in time, or behind-the-scenes anecdote.
Examples:
1. "Two years ago we packed our first 20 orders on a kitchen table."
2. "I tested this sunscreen during a 42-degree afternoon in Delhi."
3. "Last week a customer told us why she switched from salon facials."
4. "When I started running 5K, my knees gave up on day three."
5. "Here is what happened when we let our intern design a kurta."

### `how_to`
Definition: Promises a step-by-step method, tutorial, or actionable guide.
Examples:
1. "How to layer vitamin C and niacinamide without irritating your skin."
2. "How to brew café-style iced pour-over at home in three minutes."
3. "Learn how to style one oversized blazer for five different occasions."
4. "How to set up your desk ergonomics so your neck stops aching."
5. "Step-by-step: build a 25g high-protein breakfast in five minutes."

### `list_number`
Definition: Uses a specific number, ranking, or counted list of items/tips.
Examples:
1. "3 mistakes ruining your cold brew extraction every single morning."
2. "5 breathable summer fabrics that never stick in monsoon humidity."
3. "4 budget tech gadgets under Rs. 2,000 I actually use daily."
4. "Top 3 stretches to unlock tight hips after sitting all day."
5. "7 hidden ingredients to check before buying your next granola."

### `curiosity_teaser`
Definition: Creates an open loop or suspenseful tease without revealing the payoff immediately.
Examples:
1. "Wait until you see what happens when we drop this phone from 6 feet."
2. "Nobody talks about the real reason your moisturizer pills under makeup."
3. "The one setting on your camera app you should turn off right now."
4. "I tried the viral 7-day matcha swap and did not expect this result."
5. "There is a hidden detail in this kurta stitching most people miss."

### `challenge_pov`
Definition: Uses a POV framing, dare, test, or relatable roleplay scenario.
Examples:
1. "POV: You finally find a mineral sunscreen with zero white cast."
2. "I challenged myself to cook 30g protein dinners for under Rs. 150."
3. "POV: Your friend borrows your mechanical keyboard and refuses to give it back."
4. "24-hour battery challenge: can this smartwatch survive a weekend trek?"
5. "POV: Trying spicy street chaat after a month of clean meal prep."

### `cta_promo` *(proposed split from GOLD_SET_PLAN.md — enabled via `brandpulse/config/labels.yaml`)*
Definition: Opens directly with a call-to-action or promotional prompt such as "Comment LINK", "Link in bio", "DM for price", or "Shop now".
Examples:
1. "Comment 'GUIDE' below and I will DM you the full checklist."
2. "Link in bio to grab the limited-edition matcha starter kit!"
3. "Follow and comment 'KURTA' for direct shopping links."
4. "DM us for wholesale pricing and custom festive gift orders."
5. "Tap the shop link before our midnight flash sale sells out."

### `other`
Definition: Simple greetings, hashtag-only openers, or lines that do not fit the 8 hook types above.
Examples:
1. "Happy Diwali from our entire studio team!"
2. "Weekend restock is now live on our website."
3. "Good morning Mumbai, our Indiranagar pop-up opens at 11 AM."
4. "Thank you for helping us reach 25,000 community members."
5. "New colorways arriving this Friday."
