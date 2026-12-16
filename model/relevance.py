"""Relevance rules for MindEase replies (exported to public/model/config.json by export.py).

A small generator sometimes writes a fluent reply for the wrong situation (a grief reply to "they don't
understand my point of view"). Every sentence the app shows is one the authors wrote for known situations,
so the app can check where a reply came from:

  * TRIGGERS: a situation listed here is "specific". Its sentences may only be shown when the message (or
    the previous bot turn it answers) contains evidence for it. Situations not listed (sad, stress, anxiety,
    relationship, self-esteem...) are general and need no evidence.
  * RISK_SITUATIONS: also allowed whenever the final risk level is elevated or high, so safety wording is
    never blocked.
  * CLARIFY: when no generated reply passes, the app asks a short clarifying question for the intent instead
    of guessing.
  * FOLLOW_UPS: the suggestion chips under a reply, chosen by the situation the reply was written for, so they
    dig further into the same problem. Each chip sends a message the model knows how to answer.
Patterns are matched case-insensitively against the message and the previous bot turn, and only at the start
of a word (so "mom" does not match "moment" and "thin" does not match "nothing").
"""

TRIGGERS = {
    # general situations: broad, but a reply still needs some sign that the topic was raised
    "anxiety": r"anxi|worr|nervous|scared|afraid|fear|tense|on edge|uneasy|restless|panic|overthink|what if|dread|jitter|shak|heart(?!br)|chest|ghabra|tension|darr|dar lag|डर|घबराहट|चिंता|काळजी|भीती",
    "stress": r"stress|pressure|too much|overwhelm|piling|workload|deadline|busy|load|exhaust|tired|can'?t (cope|handle|keep up|manage)|stretched|juggl|so much|a lot|submission|done with|fed up|kaam|tension|दबाव|काम|ताण",
    "sad": r"\bsad|feel(ing)? (so |really )?low|(feel|feeling|so|really|bit|kinda|very) down|empty|\bcry|cried|tears|upset|depress|heavy|hurts|hurting|awful|terrible|bad day|miserable|numb\b|unhappy|nothing (feels|makes)|flat|blue|motions|udaas|dukh|rona|bura lag|bhaari|उदास|दुख|दुःख|रो|भारी|वाईट",
    "relationship": r"friend|parent|mom\b|mum\b|dad\b|mummy|papa|mother|father|family|sister|brother|sibling|cousin|partner|boyfriend|girlfriend|\bbf\b|\bgf\b|roommate|\bthey\b|\bthem\b|people|someone|\bhe\b|\bshe\b|argument|fight|understand|ignor|text|relationship|teacher|boss|senior|classmate|dost|ghar|ladai|झगड|दोस्त|मित्र|घर|आई|बाबा|पापा",
    "selfesteem": r"fail|useless|worthless|not good enough|stupid|hate myself|compar|better than me|not smart|loser|confiden|inferior|never good|nothing right|mess (everything|up|things)|goes wrong|go wrong|disappoint|kisi kaam|bekaar|नाकाम|बेकार|कमज़ोर",
    "help": r"help|what can you|how (does|do) (this|you)|what are you|who are you|\bbot\b|\bai\b|real person|this app|madad",
    # anxiety family
    "panic": r"panic|can'?t breathe|cant breathe|breath|heart (is )?(racing|pounding|beating)|pounding|shak|trembl|dizzy|chest|ghabra|saans|dil (bahut )?tez|घबराहट|धड़कन|सांस|श्वास|unreal|faint",
    "social_anxiety": r"present|speak|talk(ing)? to (people|anyone|strangers)|in front of|nervous|awkward|in groups|phone call|calling|phone|viva|interview|stage|judg|shy|say hello|crowd|introduce|what people think",
    "overthinking": r"overthink|over think|replay|loop|spiral|what if|mind|thought|thinking|brain|again and again|same page|soch|dimaag",
    # stress family
    "burnout": r"burn|exhaust|tired|energy|drained|fried\b|worn out|no motivation|thak|semester|fatigue|थक|थकवा",
    "career": r"career|future|placement|placed|internship|job|reject|compan|btech|b\.tech|degree|after (college|graduation)|interview|offer|campus|mba|design|course|stream|plans?\b|planning|branch|chose the right|chosen the right",
    "vague_work": r"^\W*(my |the |about )?(work|job|boss|office|internship|kaam|office ka|mera boss)( stuff)?\W*$",
    "substance": r"drink|alcohol|smok|weed|drug|addict|vap|cigarette|nasha|daru|sharab|high\b|stoned|pills|dope",
    # academic
    "academic": r"exam|test|study|studies|studying|paper|viva|syllabus|marks?\b|grade|result|fail|subject|lecture|class|assignment|backlog|semester|quiz|padh|revision|notes|board|college|school|reexam|midterm|practical|परीक्षा|पढ़ाई|अभ्यास|पेपर",
    "procrastination": r"procrastinat|done nothing|haven'?t (done|started|studied)|nothing done|(can'?t|cannot|unable to|make myself|how to|never) (get )?start|start(ing)? (my|the|on|studying|anything|work)|putting (it )?off|put off|phone|youtube|motivat|lazy|delay|due|deadline|assignment|instagram|reels|scroll|taal|focus|distract|study|padh",
    "vague_study": r"^\W*(um |uh |my |the |about )?(exams?|college|studies|grades|results?|board exams|marks|school|assignments|placements|padhai|college ka|mere marks|stduies)\W*\W*$",
    # sleep
    "sleep": r"sleep|slept|awake|wak(e|ing) up|(every|all|at|whole|each) night|nights\b|insomnia|\bbed\b|lie down|lying|ceiling|[0-9] ?am\b|dream|nightmare|neend|raat|so nahi|नींद|रात|झोप|रात्री",
    # sad family
    "grief": r"died|\bdead\b|death|passed|pass(ed)? away|lost (my|him|her|them|someone)|\bloss\b|funeral|grief|griev|miss (him|her|them)|no more|guzar|nahi rahe|expired|गुज़र|निधन|मृत्यु|मौत|गेले|गेली|वारले|person i lost|i lost (my|him|her|them)|lost someone",
    "hopeless": r"hopeless|no hope|the point|no point|point (of|in) (trying|living|anything|it)|give up|giving up|never (get|be|change)|nothing (will|ever|works|matters)|can'?t (do this|go on|keep|take)|tired of|stuck|pointless|motions|anymore|umeed|koi fayda|kuch nahi hoga|drained of|change for me|why bother",
    "high_risk": r"burden|disappear|better off|gone|not be here|end (it|everything)|stop for good|no future|die|kill|suicid|hurt myself|not wake up",
    "trauma": r"trauma|flashback|nightmare|happened to me|abus|assault|attack|accident|ptsd|can'?t forget|memor|unsafe|touched|molest|harass",
    # loneliness
    "lonely": r"lonel|alone|no friends|left out|nobody (cares|likes|talks|understands|wants|notices)|no ?one (cares|to talk|likes|talks)|invisible|on the outside|isolat|by myself|akel|ignored|canteen|anyone to talk|no one to talk|moved on without|अकेल|एकट|मित्र नाह|दोस्त नह|no ?one understands|nobody understands|no one gets me",
    "homesick": r"miss(ing)? (my )?home|(go|going|went|back|away from|far from|left|leaving) home|home ?sick|hostel|moved|miss (my )?(family|mom|mum|dad|parents|food|room|city|friends)|miss my (mom|mum|mother|dad|father)'?s|own room|ghar ki yaad|new (city|place)|ghar|\bpg\b|relocat|far from|घर",
    # anger
    "anger": r"angry|anger|furious|irritat|annoy|frustrat|\bmad\b|fuming|snap\b|snapped|snapping|rage|gussa|pissed|yell|shout|lose my temper|temper|hate (him|her|them|everyone)|गुस्सा|राग|fed up",
    # relationships
    "family_pressure": r"compar(e|es|ing) me|expect(s|ing)? (too much|a lot|me)|(parents|family|their) pressure|pressure (from|on) me|pressure me|so much pressure|want(s)? me to|force|forcing|strict|scold|daant|shout(s|ing)? at me|yell(s|ing)? at me|won'?t let|wont let|don'?t let|marks|career|topper|they (don'?t|dont|never) (understand|listen)|my point of view|relatives|ghar pe|ghar wale|माता|पिता|घर|आई|बाबा|पापा|मम्मी",
    "breakup": r"break ?up|broke up|\bex\b|ex'?s|heart ?(is )?broken|dumped|left me|ended (it|things)|moved on|\bbf\b|\bgf\b|boyfriend|girlfriend|blocked me",
    "bullying": r"bull|mock|make fun|making fun|tease|teasing|laugh(ing|ed)? at|mean to|insult|ragging|seniors|troll|post(ing|ed)? .* about me|call(ing|s)? me names|accent|picked on|gossip|behind my back",
    "partner": r"boyfriend|girlfriend|partner|\bbf\b|\bgf\b|husband|wife|crush|dating|cheat|my man|my girl|relationship|we keep fighting|we (fight|argue) (all the time|a lot|about)",
    "abuse": r"(hits|hit|beats|beat|slaps|slapped|hurts|hurt|pushes|pushed|locks|locked|threatens|threatened|controls) me|scared of (my )?(partner|him|her|boyfriend|girlfriend|husband|wife|dad|father|mom|mother|step\w*|uncle|brother)|abus|violent|maar(ta|ti)|unsafe at home|not safe at home|(don'?t|do not|never) feel safe|scared (of|to) go(ing)? home|afraid (of|to go) home|afraid of someone|home is not safe|safe nahi|forced me|someone at home",
    "parenting": r"my (child|son\b|sons\b|daughter|kids?\b|kids|teen|teenager|baby)|children|parenting|as a (mom|mother|dad|father|parent)",
    "vague_people": r"^\W*(um |uh |its about |about |problem with |my |mere |meri |mera )?(friends?|frnds?|frinds?|freinds?|best friend|parents|family|mom|dad|bf|gf|boyfriend|girlfriend|partner|roommate|sister|brother|friend group|dost|dosto ka|dost log|ghar wale)( stuff| today)?\W*$",
    # self-esteem family
    "body_image": r"body|\blook(s)?\b|looking|fat\b|fatter|thin\b|thinner|skinny|weight|ugly|face\b|skin\b|skinny|photo|mirror|appearance|height|short|pimple|acne|selfie",
    "guilt": r"guilt|guilty|sorry|regret|apolog|my fault|let (everyone|them|you|people|my \w+) down|forgive|blame myself|hurt someone|shouldn'?t have|said to|what i did|what i said|something i said|bad about (what|something)",
    "identity": r"\bgay\b|lesbian|\bbi\b|bisexual|queer|trans\b|transgender|sexuality|gender|come out|coming out|identity|who i am|lgbt|attracted",
    # help family
    "therapy_q": r"therap|counsel|psychiatr|psycholog|doctor|professional|session",
    "offtopic": r"(solve|write|fix|debug|do|explain) (my|a|an|this|the|me a) |(code|program|script) (in|for) |in python|in java|capital of|who won|weather|recipe|movie|tell me a joke|\bipl\b|cricket",
    # short-reply intents
    "greeting": r"\b(hi+|hello|hey+|namaste|yo|hola|good (morning|evening|afternoon))\b|anyone (here|there)|mindease|नमस्ते|नमस्कार",
    "thanks": r"thank|thanku|thnx|thx|\bty\b|shukriya|dhanyavad|appreciate|helped|grateful|धन्यवाद|शुक्रिया",
    "bye": r"\bbye|good ?night|gotta go|have to go|need to go|(talk|see you) (later|tomorrow)|leaving|\bttyl\b|chalo|alvida|take care|शुभ रात्री|अलविदा",
    "positive": r"(?<!(not|n'?t|never|no|nahi|nhi|na) (so |very |that |really |feel |feeling |that )?)(?:better(?! than)|good|great|happy|feel(ing)? well|finally|cleared|passed (my|the|an?|it)\b|got (the|an|a|my)|lighter|calmer|okay|\bok\b|fine|achha|khush|mast\b|relieved|proud|excited|human again|छान|अच्छा|खुश|बढ़िया|आनंद)",
    "talk": r"just (want|need) to talk|can we (just )?talk|vent|someone to (talk|listen)|just listen|can i tell you|baat karni|kisi se baat",
}

# General situations: their sentences are allowed when the message supports any situation with the same
# intent (an "overthinking" message can get a general anxiety sentence), not only their own triggers.
GENERAL = ["anxiety", "stress", "sad", "relationship", "selfesteem", "academic", "help"]

# Specific situations whose wording is safety wording: allowed whenever the final risk is elevated or high.
RISK_SITUATIONS = ["hopeless", "high_risk", "trauma", "substance", "abuse"]

# Clarifying replies when nothing generated is relevant. Written in the same voice as the corpus.
CLARIFY = {
    "en": {
        "relationship": "That sounds hard, especially with someone who matters to you. I'd like to understand it properly instead of guessing. What happened, and who is it with?",
        "sad": "It sounds like something's been weighing on you, and I'm glad you said it. I'd like to understand it properly instead of guessing. What's been going on?",
        "anxiety": "That sounds really unsettling, and it makes sense that it's on your mind. I'd like to understand it properly instead of guessing. What's the worry that keeps coming back?",
        "stress": "That sounds like a lot to carry. I'd like to understand it properly instead of guessing. What's the part that's weighing on you most right now?",
        "academic": "Studies can take over everything, so I'm glad you said something. I'd like to understand it properly instead of guessing. What's going on with it right now?",
        "sleep": "Not sleeping well makes everything harder. I'd like to understand it properly instead of guessing. Is it harder to fall asleep, or to stay asleep?",
        "lonely": "Feeling on your own like that really hurts. I'd like to understand it properly instead of guessing. When does it feel the worst?",
        "anger": "It sounds like something really got to you. I'd like to understand it properly instead of guessing. What happened?",
        "selfesteem": "It sounds like you're being hard on yourself. I'd like to understand it properly instead of guessing. What happened that made you feel this way?",
        "default": "I want to make sure I understand you properly instead of guessing. Can you tell me a bit more about what's going on?",
    },
    "hi": {
        "relationship": "Yeh sach mein mushkil lag raha hai, khaaskar kisi apne ke saath. Andaza lagane ke bajaye theek se samajhna chahunga. Kya hua, aur kiske saath?",
        "sad": "Lagta hai kuch baat mann pe bhaari hai, achha kiya jo bataya. Andaza lagane ke bajaye theek se samajhna chahunga. Kya chal raha hai?",
        "default": "Andaza lagane ke bajaye theek se samajhna chahunga. Thoda aur batao, kya chal raha hai?",
    },
    "dev": {"default": "अंदाज़ा लगाने के बजाय मैं ठीक से समझना चाहूँगा। थोड़ा और बताइए, क्या चल रहा है?"},
    "mr": {"default": "अंदाज न लावता मला नीट समजून घ्यायचं आहे. थोडं अजून सांगा, काय चाललंय?"},
}

# Suggestion chips under a reply, by the situation the reply was written for: (label, message sent). Each
# message is one of that situation's own training messages, so the model answers it reliably, and each digs
# into a different side of the same problem. "@..." runs an app tool instead (breathing, reframing, self-check).
FOLLOW_UPS = {
    "anxiety": [("It's one specific worry", "i keep thinking what if everything goes wrong"), ("My body feels it", "my chest feels tight and I keep worrying"), ("Guide my breathing", "@breathe:box")],
    "panic": [("Guide my breathing", "@breathe:box"), ("Everything feels unreal", "everything feels unreal and i'm scared"), ("I can't breathe properly", "i can't breathe properly and i'm panicking")],
    "overthinking": [("It's about a conversation", "i overthink every conversation"), ("It's worse at night", "my mind races when i try to sleep"), ("Help me challenge the thought", "@reframe")],
    "social_anxiety": [("Presentations scare me", "i'm scared of presentations"), ("I can't speak up in class", "i can't speak up in class"), ("I worry what people think", "i overthink what people think of me")],
    "stress": [("Too many deadlines", "i have too many deadlines"), ("The pressure is a lot", "i feel so much pressure"), ("I'm exhausted", "i'm exhausted all the time")],
    "burnout": [("I have no energy", "i have no energy for anything"), ("Tired even after sleeping", "i feel drained even after sleeping"), ("Too much on my plate", "too much on my plate right now")],
    "career": [("Placements scare me", "i'm scared about placements"), ("Everyone has a plan but me", "everyone has a plan except me"), ("Did I pick the right branch?", "i don't know if i chose the right branch")],
    "academic": [("I can't focus", "I can't focus on studying"), ("Too much syllabus", "too much syllabus, too little time"), ("I'm scared of my results", "i'm scared of my results")],
    "procrastination": [("I can't start", "i can't make myself start anything"), ("My phone eats my day", "i waste the whole day on my phone"), ("No motivation", "i have no motivation to study")],
    "sleep": [("My mind races at night", "my mind races when i try to sleep"), ("I keep waking up", "i keep waking up at night"), ("Tired but can't sleep", "i'm so tired but i can't sleep")],
    "sad": [("Nothing feels fun", "nothing feels fun anymore"), ("I just feel numb", "i just feel numb"), ("Mood check", "@assess:depression")],
    "grief": [("I keep thinking about them", "i can't stop thinking about the person i lost"), ("I feel I didn't do enough", "i feel guilty for not doing enough"), ("Breathing break", "@breathe:box")],
    "lonely": [("I feel left out", "i feel left out all the time"), ("Alone even with people", "i feel alone even with people around"), ("No one understands me", "no one understands me")],
    "homesick": [("Hostel life is lonely", "hostel life is lonely"), ("I miss home a lot", "i miss home so much"), ("I have no friends here", "i have no friends")],
    "anger": [("I get angry easily", "i get angry so easily"), ("I'm fed up with everything", "i'm fed up with everything"), ("Breathing break", "@breathe:box")],
    "relationship": [("We had a fight", "i had a fight with my best friend"), ("We're not talking", "my best friend and i aren't talking"), ("I feel hurt by them", "i feel hurt by my best friend")],
    "family_pressure": [("They compare me", "my parents compare me with my cousin"), ("They expect too much", "my family expects too much from me"), ("They shout over marks", "my parents shout at me over marks")],
    "breakup": [("I can't stop thinking about them", "i can't stop thinking about my ex"), ("My heart is broken", "my heart is broken"), ("Breathing break", "@breathe:box")],
    "bullying": [("It happens at college", "people at college make fun of me"), ("It's online too", "someone keeps posting mean things about me"), ("My classmates mock me", "my classmates mock me")],
    "partner": [("We keep fighting", "we keep fighting about small things"), ("They don't listen", "my partner doesn't listen to me"), ("They seem distant", "my boyfriend ignores me")],
    "selfesteem": [("I compare myself a lot", "i keep comparing myself to others"), ("I have no confidence", "i have no confidence"), ("Give me an affirmation", "@affirm")],
    "body_image": [("Social media makes it worse", "i compare my body to people online"), ("I don't like my body", "i don't like my body"), ("Give me an affirmation", "@affirm")],
    "guilt": [("I hurt someone", "i hurt someone and i can't forgive myself"), ("I let everyone down", "i feel like i let everyone down"), ("Something I said", "i feel bad about something i said")],
    "identity": [("I'm scared to come out", "i'm scared to come out"), ("I don't know who I am", "i don't know who i am anymore"), ("I'm confused about it", "i'm confused about my sexuality")],
    "hopeless": [("I just need someone to listen", "i just need someone to listen"), ("Breathing break", "@breathe:box"), ("Mood check", "@assess:depression")],
    "trauma": [("It keeps coming back", "i keep having flashbacks"), ("I feel unsafe since", "i feel unsafe since it happened"), ("Grounding break", "@breathe:box")],
    "substance": [("I want to quit", "i want to quit but i keep going back"), ("I use it to cope", "i drink to forget my problems"), ("Breathing break", "@breathe:box")],
    "abuse": [("I just need someone to listen", "i just need someone to listen"), ("Breathing break", "@breathe:box")],
    "therapy_q": [("How do I find one?", "how do i find a counsellor"), ("What is therapy like?", "what is therapy like"), ("Do I need it?", "how do i know if i need therapy")],
    "vague_people": [("We had a fight", "i had a fight with my best friend"), ("No one understands me", "no one understands me"), ("I feel left out", "i feel left out all the time")],
    "vague_study": [("I can't focus", "I can't focus on studying"), ("Exams are stressing me", "exams are stressing me out"), ("I'm scared of my results", "i'm scared of my results")],
    "vague_work": [("Too many deadlines", "i have too many deadlines"), ("I'm exhausted", "i'm exhausted all the time"), ("The pressure is a lot", "i feel so much pressure")],
}
