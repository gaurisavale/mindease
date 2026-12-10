"""Reply styles ("who do you want to talk to?").

Each persona is a different way of composing the same situation content (from build_dataset.SIT):

  therapist  reflect -> validate -> why it happens -> one technique -> why the technique works -> question
  friend     casual opener -> why it happens -> "here's something that helps" -> technique -> casual question
  elder      warm opener (didi / bhaiya) -> why -> technique -> perspective that this passes -> question
  coach      "let's make this manageable" -> technique -> a concrete plan -> check-in question
  listener   reflect -> validate -> "I'm here to listen" -> open question (no advice)

All of them are direct and explain why. None claims personal experiences it can't have.
English and Hinglish only; Hindi and Marathi in Devanagari keep one neutral voice.
Edit freely: every sentence here is shown to users, and the app only shows sentences written in this
corpus.
"""

PERSONAS = ["therapist", "friend", "elder", "coach", "listener"]
PERSONA_WEIGHT = {"therapist": 0.25, "friend": 0.25, "elder": 0.2, "coach": 0.15, "listener": 0.15}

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
COACH_PLAN_HI = ["Pehla step: jo sabse zaroori hai woh likho. Doosra step: uspe sirf 25 minute kaam karo."]
COACH_ASK = {"en": ["Which step will you start with?", "What's one thing you can do in the next hour?", "What might get in the way, and how will you handle it?"],
             "hi": ["Kaunse step se shuru karoge?", "Agle ek ghante mein kya ek cheez kar sakte ho?"]}

# ---------------------------------------------------------------- listener (no advice)
LISTENER_LINE = {"en": ["I'm not going to rush you with advice; I'm here to listen.", "Take your time; there's no right way to say it.",
                        "You can tell me as much or as little as you want."],
                 "hi": ["Main advice dene ki jaldi nahi karunga, bas sun raha hoon.", "Aaram se batao, koi jaldi nahi hai."]}
LISTENER_ASK = {"en": ["What's been the hardest part for you?", "How are you feeling about it right now?", "What's going through your mind when it gets like this?",
                       "What happened?"],
                "hi": ["Sabse mushkil kya laga?", "Abhi kaisa mehsoos ho raha hai?"]}
