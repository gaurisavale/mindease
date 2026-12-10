"""Reply styles ("who do you want to talk to?").

Each persona is a different way of composing the same situation content (from build_dataset.SIT):

  therapist  reflect -> validate -> why it happens -> one technique -> why the technique works -> question
  friend     casual opener -> why it happens -> "here's something that helps" -> technique -> casual question
  sibling    older sibling (didi / bhaiya): casual-honest opener -> straight talk -> why -> technique -> question
  elder      wise elder: patient opener -> why -> technique -> perspective that this passes -> question
  coach      "let's make this manageable" -> technique -> a concrete plan -> check-in question
  listener   reflect -> validate -> "I'm here to listen" -> open question (no advice)

All of them are direct and explain why. None claims personal experiences it can't have.
English and Hinglish only; Hindi and Marathi in Devanagari keep one neutral voice.
Edit freely: every sentence here is shown to users, and the app only shows sentences written in this
corpus.
"""

PERSONAS = ["therapist", "friend", "sibling", "elder", "coach", "listener"]
PERSONA_WEIGHT = {"therapist": 0.2, "friend": 0.2, "sibling": 0.17, "elder": 0.15, "coach": 0.14, "listener": 0.14}

# Age group chosen in the app. It changes who the reply points to for more support:
# teens (13-17) -> a parent, teacher or school counsellor, and Child Helpline 1098 for abuse and risk;
# young adults (18-25) -> a college counsellor or someone they trust.
AGES = ["teen", "adult"]
AGE_WEIGHT = {"teen": 0.45, "adult": 0.55}
AGE_TALK = {  # added to elevated-risk replies (hopelessness, trauma, substance use)
    "teen": {"en": ["It could really help to tell a parent, a teacher or your school counsellor what's been going on.",
                    "Please think about telling one adult you trust, at home or at school, so you're not carrying this alone."],
             "hi": ["Kisi parent, teacher ya school counsellor ko batana sach mein madad kar sakta hai.",
                    "Ghar ya school mein kisi ek bharose ke bade ko zaroor batao, taaki tum yeh akele na utha rahe ho."]},
    "adult": {"en": ["It could really help to talk to your college counsellor or someone you trust about what's been going on.",
                     "Please think about telling one person you trust, so you're not carrying this alone."],
              "hi": ["College counsellor ya kisi bharose ke insaan se baat karna sach mein madad kar sakta hai.",
                     "Kisi ek bharose ke insaan ko zaroor batao, taaki tum yeh akele na utha rahe ho."]},
}
AGE_CHILDLINE = {"en": ["If you're under 18, you can also call the Child Helpline on 1098; it's free and open day and night."],
                 "hi": ["Agar tum 18 se chhote ho, toh Child Helpline 1098 pe bhi call kar sakte ho, free hai aur din-raat khula hai."]}
AGE_BACKUP = {  # sometimes added to everyday topics
    "teen": {"en": ["If it keeps building up, a teacher or school counsellor you trust can help too.",
                    "If it doesn't ease, it's okay to bring a parent or a teacher into it."],
             "hi": ["Agar yeh badhta rahe, toh kisi bharose ke teacher ya school counsellor se bhi madad le sakte ho."]},
    "adult": {"en": ["If it keeps building up, your college counsellor can help too.",
                     "If it doesn't ease, talking to a counsellor is a normal, sensible next step."],
              "hi": ["Agar yeh badhta rahe, toh college counsellor se bhi madad le sakte ho."]},
}

# intents that get persona-specific wording; others (greeting, thanks, bye, help, talk, positive) stay neutral
CORE = ["anxiety", "stress", "academic", "sleep", "sad", "lonely", "anger", "relationship", "selfesteem"]
# Situations where the per-intent persona openers, plans and explanations fit. Elsewhere a persona keeps its
# own bridge / perspective / question lines but uses the situation's own reflection and technique.
HOME = {"anxiety": {"anxiety", "panic", "overthinking", "social_anxiety"}, "stress": {"stress", "burnout"},
        "academic": {"academic", "procrastination"}, "sleep": {"sleep"}, "sad": {"sad"}, "lonely": {"lonely", "homesick"},
        "anger": {"anger"}, "relationship": {"relationship", "family_pressure", "partner"}, "selfesteem": {"selfesteem"}}
# Situations that always use the careful neutral voice, whatever style was chosen (safety: a casual opener or
# a "most disagreements can be repaired" line is wrong for abuse, trauma, grief or hopelessness).
SENSITIVE = {"abuse", "trauma", "substance", "hopeless", "high_risk", "grief"}

# ---------------------------------------------------------------- shared
VALIDATE = {
    "en": ["Thank you for trusting me with this.", "It makes sense that you'd feel this way.",
           "What you're feeling is real, even if other people don't see it.", "You don't have to have it all figured out right now.",
           "It takes courage to put this into words.", "You're not overreacting; this is genuinely a lot.",
           "Anyone in your place would find this hard.", "I'm glad you reached out instead of keeping it in.",
           "You don't have to carry this by yourself.", "It's okay to not be okay for a while."],
    "hi": ["Bataane ke liye shukriya, yeh aasaan nahi hota.", "Aisa mehsoos karna bilkul samajh aata hai.",
           "Abhi sab kuch samajhna zaroori nahi hai.", "Tum overreact nahi kar rahe, yeh sach mein bahut hai.",
           "Yeh sab akele uthane ki zaroorat nahi hai."],
}

# why the suggested technique works (the "explain your reasoning" part)
REASON = {
    "anxiety": ["This works because slowing your breath tells your body the danger has passed, and the mind follows.",
                "Writing the worry down helps because a vague fear feels bigger than a specific one."],
    "stress": ["Breaking it down helps because your brain can only act on one thing at a time.",
               "Seeing it on paper helps because you stop spending energy just remembering everything."],
    "academic": ["Short focused blocks help because they're easier to start and your memory holds them better.",
                 "Testing yourself works better than rereading because recalling is what makes things stick."],
    "sleep": ["Keeping the bed for sleep helps your brain relearn that bed means rest, not worry.",
              "A fixed wake-up time works because it resets your body clock faster than an early bedtime."],
    "sad": ["Small actions help because mood often follows what we do, not the other way round.",
            "Talking to someone helps because heavy feelings get lighter when they're shared."],
    "lonely": ["Small, regular contact builds closeness faster than waiting for one big connection.",
               "Reaching out first helps because many people feel the same and are waiting for someone else to start."],
    "anger": ["Pausing works because your body needs a few minutes before the calm, thinking part of your brain takes over again.",
              "Naming the feeling underneath helps because it's easier to fix hurt than to argue about anger."],
    "relationship": ["Starting with how you feel, not what they did, makes it much easier for the other person to listen.",
                     "Waiting until you're both calm helps because nobody hears well in the middle of a fight."],
    "selfesteem": ["Noticing evidence for yourself slowly balances the inner critic, which only remembers mistakes.",
                   "Talking to yourself like a friend works because the harsh voice is a habit, and habits can change."],
}
REASON_HI = {k: [] for k in CORE}
REASON_HI.update({
    "anxiety": ["Yeh isliye kaam karta hai kyunki dheemi saans body ko batati hai ki khatra nahi hai."],
    "stress": ["Chhote hisson mein todne se dimaag ek time pe ek cheez pe dhyaan de paata hai."],
    "academic": ["Chhote focused sessions shuru karna aasaan hai aur yaad bhi zyada rehta hai."],
    "sleep": ["Bistar sirf sone ke liye rakhne se dimaag phir se seekhta hai ki bed matlab aaram."],
    "sad": ["Chhote kaam isliye madad karte hain kyunki mood aksar hamare kaam ke peeche chalta hai."],
})

# A reason is only used when the chosen technique is the one it explains (regex on the technique text),
# so a breathing reason never follows a "name the loop" technique.
REASON_MATCH = {
    REASON["anxiety"][0]: r"breath|out for|saans",
    REASON["anxiety"][1]: r"writ|name the worry|loop a name|likh",
    REASON["stress"][0]: r"shrink|one thing|drop or delay|chhoti|ek kaam",
    REASON["stress"][1]: r"write everything",
    REASON["academic"][0]: r"25 minute|25-minute|first step|one page|tiny|25 minute",
    REASON["academic"][1]: r"test yourself|questions",
    REASON["sleep"][0]: r"awake for 20|get up",
    REASON["sleep"][1]: r"wake up at the same|wake-up time",
    REASON["sad"][0]: r"tiny thing|small step|movement|daylight|chhota kaam",
    REASON["sad"][1]: r"\btalk|tell someone",
    REASON["lonely"][0]: r"regular|routine|fixed time",
    REASON["lonely"][1]: r"one message|reach|message",
    REASON["anger"][0]: r"step(ping)? away|breath|door jao",
    REASON["anger"][1]: r"underneath|hurt",
    REASON["relationship"][0]: r"how it feels|how you feel|'I'|I sentence|I felt|kaisa lagta|feel karta|bura laga",
    REASON["relationship"][1]: r"calm moment|space before|shaant",
    REASON["selfesteem"][0]: r"three things|evidence|teen cheezein",
    REASON["selfesteem"][1]: r"friend",
}
REASON_MATCH.update({
    REASON_HI["anxiety"][0]: r"saans", REASON_HI["stress"][0]: r"chhoti|ek kaam", REASON_HI["academic"][0]: r"25 minute|chhota|pehla step",
    REASON_HI["sleep"][0]: r"bistar|bed", REASON_HI["sad"][0]: r"chhota kaam",
})


def reasons_for(reasons, act):
    """Reasons that explain this particular technique (none if there is no technique)."""
    import re
    if not act:
        return []
    return [r for r in reasons if r in REASON_MATCH and re.search(REASON_MATCH[r], act, re.I)]


# ---------------------------------------------------------------- friend (same age)
FRIEND_OPEN = {
    "anxiety": ["Ugh, that anxious feeling is the worst, and honestly it makes total sense you're feeling it.",
                "Okay, that sounds really stressful, and I'm glad you told me instead of sitting with it alone."],
    "stress": ["Honestly, that's a lot on your plate, no wonder you're fried.", "Okay, that's way too much at once, anyone would feel stretched."],
    "academic": ["Ugh, exam stress is so real, and you're definitely not the only one panicking.",
                 "Honestly, that study pressure sounds rough, and it's okay that it's getting to you."],
    "sleep": ["Ugh, not sleeping messes with everything, I'm sorry you're dealing with that.",
              "Honestly, lying awake at night is the worst, and it makes the next day so much harder."],
    "sad": ["Hey, I'm really sorry you're feeling this low, that sounds so heavy.",
            "Honestly, that sounds really hard, and you don't have to pretend you're fine with me."],
    "lonely": ["That feeling of being left out really stings, and I'm glad you said it.",
               "Honestly, feeling alone like that is so hard, and way more people feel it than talk about it."],
    "anger": ["Okay, that would annoy anyone, your frustration makes sense.", "Ugh, that sounds so unfair, no wonder you're fuming."],
    "relationship": ["Ugh, things being off with someone close is so draining.", "Honestly, that sounds really messy, and it's normal for it to stay on your mind."],
    "selfesteem": ["Hey, I hate that you're being this hard on yourself.", "Honestly, comparing yourself like that is exhausting, and it's not the full picture of you."],
}
FRIEND_BRIDGE = {"en": ["Here's one thing that genuinely helps.", "Okay, small idea that actually works.", "Real talk, this helps a lot of people."],
                 "hi": ["Ek cheez try karo, sach mein kaam karti hai.", "Chhota sa idea hai, kaafi helpful hai."]}
FRIEND_ASK = {"en": ["What's been the worst part of it?", "Do you want to talk it through, or just vent for a bit?", "What's going on in your head right now?"],
              "hi": ["Sabse bura kya lag raha hai isme?", "Baat karni hai ya bas thoda vent karna hai?"]}
FRIEND_OPEN_HI = ["Yaar, sach mein yeh bahut tough lag raha hai.", "Arre, samajh sakta hoon, yeh kaafi heavy hai.", "Uff, yeh toh sach mein bahut irritating hai."]

# ---------------------------------------------------------------- elder (didi / bhaiya)
ELDER_OPEN = {
    "anxiety": ["I can hear how worried you are, and this feeling is very common at your age.",
                "Let's slow down for a minute, because worry makes everything look bigger than it is."],
    "stress": ["You're trying to hold everything at once, and that's too much for anyone.", "I know it feels like everything is urgent right now, but not all of it is."],
    "academic": ["Exams feel like everything right now, and I understand why.", "I know how heavy exam pressure feels, and facing it at all already takes effort."],
    "sleep": ["When sleep goes, everything else feels harder, so let's look after that first.", "Your body is tired and your mind won't rest, and that's a hard combination."],
    "sad": ["I'm sorry you're feeling this low; it's good that you didn't keep it inside.", "Some phases of life feel heavier than others, and this sounds like one of them."],
    "lonely": ["Feeling alone is painful, especially when everyone else seems settled.", "Being far from your people or feeling unseen is hard, and I understand."],
    "anger": ["It's okay to feel angry; what matters is what you do with it.", "Your anger is telling you something important, so let's listen to it calmly."],
    "relationship": ["Trouble with people we care about hurts the most, I understand.", "Disagreements with people close to us are painful, but most of them can be repaired."],
    "selfesteem": ["You're being much harder on yourself than you would ever be on a friend.", "Comparing yourself with others will always leave you feeling short; you're on your own path."],
}
ELDER_PERSPECTIVE = {"en": ["Phases like this feel endless when you're in them, but they do pass.", "Many people your age go through exactly this and come out of it stronger.",
                            "Be patient with yourself; you're still learning, and that's how it should be.", "One step at a time is enough; you don't have to solve everything today."],
                     "hi": ["Aise phase lagte hain ki kabhi khatam nahi honge, par guzar jaate hain.", "Ek time pe ek kadam kaafi hai, sab aaj hi solve nahi karna."]}
ELDER_ASK = {"en": ["Tell me, what's weighing on you the most?", "Have you been able to talk to anyone at home about this?", "What would make today a little easier for you?"],
             "hi": ["Batao, sabse zyada kya pareshaan kar raha hai?", "Ghar pe kisi se is baare mein baat hui?"]}
ELDER_OPEN_HI = ["Main samajh sakta hoon, is umar mein yeh bahut common hai.", "Ruko, thoda dheere chalte hain, sab ek saath solve nahi karna.", "Achha kiya jo bataya, andar rakhne se yeh aur bhaari ho jaata hai."]

# ---------------------------------------------------------------- older sibling (didi / bhaiya)
SIBLING_OPEN = {
    "anxiety": ["Okay, I know that anxious feeling, and I'm not going to tell you to just relax.",
                "Hey, that racing, tight feeling is horrible, and you're not being dramatic."],
    "stress": ["Okay, that is genuinely too much at once, so let's not pretend it isn't.", "Honestly, anyone would feel squeezed by all that."],
    "academic": ["Okay, exam pressure is real, and I'm not going to lecture you about it.",
                 "Hey, falling behind before exams feels awful, but it's more fixable than it looks right now."],
    "sleep": ["Okay, no sleep makes everything feel ten times worse, so let's sort that first.",
              "Hey, lying awake with your brain on full volume is exhausting."],
    "sad": ["Hey, I'm really glad you told me instead of keeping it in.", "Okay, that sounds really heavy, and you don't have to act fine with me."],
    "lonely": ["Hey, feeling left out stings, and I'm not going to brush it off.", "Okay, being lonely while everyone seems sorted is really hard."],
    "anger": ["Okay, I get why you're angry, and I'd be annoyed too.", "Fair, that would get to anyone."],
    "relationship": ["Okay, things going wrong with someone close is the worst kind of stress.",
                     "Hey, I can tell this is really getting to you, so let's look at it properly."],
    "selfesteem": ["Hey, I'm going to be honest: you're being way harder on yourself than you deserve.",
                   "Okay, stop for a second, because comparing yourself like that isn't fair to you."],
}
SIBLING_STRAIGHT = {"en": ["I'll be straight with you because I'm on your side.", "You're not overreacting, but you also don't have to carry this alone.",
                           "Not going to sugarcoat it: this is hard, and it's also something you can get through."],
                    "hi": ["Seedhi baat bolunga, kyunki main tumhari side hoon.", "Tum overreact nahi kar rahe, par yeh akele uthane ki zaroorat bhi nahi."]}
SIBLING_ASK = {"en": ["So tell me properly, what's actually going on?", "Have you told anyone else yet, or is it just you holding this?",
                      "Do you want a plan, or do you just need to vent first?"],
               "hi": ["Achha, ab theek se batao, asal mein kya ho raha hai?", "Kisi aur ko bataya hai, ya sab akele hi utha rahe ho?"]}
SIBLING_OPEN_HI = ["Dekh, yeh sach mein heavy hai, aur main isko halke mein nahi lunga.", "Arre, itna sab akele kyun utha rahe ho?",
                   "Sach bolun toh koi bhi is situation mein pareshaan hota."]

# ---------------------------------------------------------------- coach
COACH_OPEN = {"en": ["Okay, let's make this manageable.", "Let's turn this into a few small steps.", "Right, let's focus on what you can do next."],
              "hi": ["Chalo, isko chhote steps mein todte hain.", "Theek hai, ab dekhte hain agla kya kar sakte ho."]}
COACH_PLAN = {
    "anxiety": ["Step one: slow your breathing for one minute. Step two: write down the exact worry. Step three: ask what's most likely, not what's worst."],
    "stress": ["First, write everything down. Then mark the one thing due soonest. Work only on that for 25 minutes before looking at the rest."],
    "academic": ["Pick one topic and set a 25-minute timer. After the break, test yourself with three questions before moving on."],
    "sleep": ["Tonight, put screens away 30 minutes before bed. Tomorrow, wake up at the same time even if you slept badly."],
    "sad": ["For today, aim for three small things: ten minutes outside, one proper meal, and one message to someone you like."],
    "lonely": ["This week, send one message to someone you'd like to know better. Then say yes to one plan, even if it feels awkward."],
    "anger": ["Next time it builds, step away and breathe out slowly five times. Reply only once your body has calmed down."],
    "relationship": ["Before you talk to them, write what you want them to understand in one sentence. Start the conversation with that."],
    "selfesteem": ["Tonight, write down three things you handled today, however small. Do it every day this week and look back on Sunday."],
}
COACH_PLAN_HI = {
    "anxiety": ["Pehla step: ek minute dheere saans lo. Doosra step: exact worry likho. Teesra step: socho sabse zyada kya hone ki sambhavna hai, sabse bura nahi."],
    "stress": ["Pehla step: sab kuch ek list mein likho. Doosra step: jo sabse pehle due hai, sirf uspe 25 minute kaam karo."],
    "academic": ["Ek topic chuno aur 25 minute ka timer lagao. Break ke baad khud se teen sawaal pucho, phir aage badho."],
    "sleep": ["Aaj raat sone se 30 minute pehle phone door rakho. Kal neend achhi na ho tab bhi same time pe utho."],
    "sad": ["Aaj ke liye bas teen chhoti cheezein: das minute bahar, ek theek se khana, aur ek pasand ke insaan ko message."],
    "lonely": ["Is hafte ek insaan ko message karo jise tum behtar jaanna chahte ho. Phir ek plan ko haan bolo, chahe awkward lage."],
    "anger": ["Agli baar gussa badhe toh wahan se hato aur paanch baar dheere saans chhodo. Jawab tabhi do jab body shaant ho jaaye."],
    "relationship": ["Baat karne se pehle ek line mein likho ki tum unhe kya samjhana chahte ho. Baat usi line se shuru karo."],
    "selfesteem": ["Aaj raat teen cheezein likho jo tumne aaj sambhali, chahe chhoti hon. Poore hafte yeh karo aur Sunday ko padho."],
}
COACH_ASK = {"en": ["Which step will you start with?", "What's one thing you can do in the next hour?", "What might get in the way, and how will you handle it?"],
             "hi": ["Kaunse step se shuru karoge?", "Agle ek ghante mein kya ek cheez kar sakte ho?"]}

# ---------------------------------------------------------------- listener (no advice)
LISTENER_LINE = {"en": ["I'm not going to rush you with advice; I'm here to listen.", "Take your time; there's no right way to say it.",
                        "You can tell me as much or as little as you want."],
                 "hi": ["Main advice dene ki jaldi nahi karunga, bas sun raha hoon.", "Aaram se batao, koi jaldi nahi hai."]}
LISTENER_ASK = {"en": ["What's been the hardest part for you?", "How are you feeling about it right now?", "What's going through your mind when it gets like this?",
                       "What happened?"],
                "hi": ["Sabse mushkil kya laga?", "Abhi kaisa mehsoos ho raha hai?"]}
