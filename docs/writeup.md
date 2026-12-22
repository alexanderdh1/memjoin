# Giving AI a memory of you

AI can explain and teach anything, but it doesn't know where to start: what you already know, or what level you're at.

So everyone gets almost the same answer, and the explanation can be either too simple or too advanced for your level.

I wanted a permanent way to fix this in Claude. I often use it to learn in my studies, and I got tired of explaining exactly how I learn every time.

So I built memjoin, an add-on for Claude Code. **It learns from you while you work, so Claude can teach you better.** It keeps track of what you've shown you can do, what you've only heard of, and how you learn best. When you ask about something, it gives Claude a hint about what you already know.

The usual way to make an AI remember you is to write everything into Markdown files: the project, your habits, your skills, all mixed together. I think the part about *you* needs something better, and this is my suggestion for an alternative. I see it as a step toward a personal AI, one that gets to know your patterns by itself, without you writing them down and keeping them up to date.

First I'll show the same question answered with and without memjoin. Then what goes wrong when your notes about yourself live in Markdown files, how memjoin does it instead, and where its weaknesses are.

## The same question, with and without memjoin

A made-up biology student asks Claude: *"the groups have unequal spread, which test should I use?"* The second time, memjoin is installed and knows a little about this student. Both answers are real.

**Without memjoin:**

> Use a **Welch test**, which doesn't assume equal variances:
>
> - **Two independent groups:** Welch's t-test
> - **Three or more independent groups:** Welch's ANOVA, followed by Games-Howell for pairwise comparisons (not Tukey, which assumes equal variances)
>
> *[a table with code for Python and R, then a list of special cases]*

**With memjoin:**

> **Use a Welch test**, which doesn't assume equal spread:
>
> - **2 independent groups:** Welch's t-test, the one you ran on leaf sizes
> - **3 or more independent groups:** Welch's ANOVA, then Games-Howell to see which pairs differ
>
> *[an example with made-up numbers and the code in Python, then a small drawing of the two spreads]*
>
> - **Standard tests pool the variance:** Student's t-test and classic ANOVA use one shared spread for all groups, which fits neither group here.
> - **Unequal group sizes make pooling riskier:**
>   - Small group has the larger spread: too many false positives
>   - Large group has the larger spread: real differences are easier to miss
>
> *[more on why it works, then what to watch out for, ending with:]*
>
> - **Reading the p-value:** it is how likely a difference at least this large would be if the true means were equal. It is not the chance that the means are equal.

If you don't speak statistics: the second answer explains that the ordinary test can make a difference look real when it may not be. The first one never says that.

Each difference comes from something memjoin had stored:

| What memjoin knew | What it changed |
|---|---|
| Uses Python | Code in Python only, not in other languages |
| Wants the example first, then the theory | The example comes first |
| Wants detail in statistics | Shows what goes wrong with the ordinary test |
| Has run a Welch t-test on leaf sizes | Reminds the student of it, and doesn't explain what a t-test is |
| Once misread what a p-value means | Says how to read it, without being asked |

I asked three times each way and show the first of each. The first four differences were there every time, the last one in two of the three. Claude is free to use the information from memjoin as it sees fit, so it doesn't always include all of it.

Both answers pick the right test, and the one with memjoin is longer. So it didn't make Claude smarter. It made the answer fit the person who asked. It's one question, so take it as an example, not as proof.

## The problem with a pile of Markdown files

Say you have several projects, each with its own notes and instructions for the AI. Some of them are about the project, and those work fine. But a lot of what ends up in there isn't about the project. It's scattered facts about you, and a project's files aren't the place for information about you.

**It doesn't say much about what you actually know.** You can write "new to statistics", but nobody keeps a list of every subject they've met and how well it went. So the AI has to guess, and the safe guess is to start with the basics. You read three paragraphs about things you already know before you get to the line you needed.

What I wanted instead is a small nudge, at the right moment, about the subject you're asking about:

| You ask about | The hint Claude gets from memjoin | What it's meant to do |
|---|---|---|
| Which t-test to use | t-test: can apply it, "ran a Welch t-test on leaf sizes" | Skip what a t-test is, go straight to the choice |
| Making a branch in Git | Git branches: heard of it, "said branches still confuse them" | Start with what a branch is |

It's the same person in both rows. "Good at programming" or "beginner" would have been wrong in one of them. And it's a hint, not an order: Claude still writes the answer, and can still get it wrong.

**The same fact lives in many places.** Let's say you (or Claude) once wrote "confused by Git branches" in your notes, and over time it ended up in several files and documents. Since then you've learned it, and you use branches every day. Which of those files still say you're confused? You fix the ones you remember. Now the AI believes different things about you depending on which file it reads.

You can put it all in one global file instead, and that solves the copying. The other problems stay:

**The file can't tell you why it says something.** "Good at statistics." Did you say that? Did the AI guess it after one right answer? Was it written last week or a year ago? Unless somebody wrote that down too, a fact and a guess look exactly the same.

**Changing a line erases the past.** When "confused by Git branches" becomes "uses Git branches", the old line is gone, or buried in old versions. Was it wrong, or was it true until last month? If you want to see what you've learned, you need a real history.

**Long sessions forget.** After a long session, Claude can start to lose track of the facts about you, because it's been a long time since it read your instructions file. memjoin asks Claude to look you up again when you ask a question or start on something new, so what it knows about you comes back when it's needed.

## What it replaces, and what it doesn't

memjoin doesn't replace your documentation. How to run the tests and why you chose that database belong in the project, where everyone who works on it can read them. What it replaces is the notes about *you*.

| Keep it in the project | Let memjoin remember it |
|---|---|
| "Run the tests with this command" | "Show a draft of the frontend first, then explain it" |
| "We chose SQLite because it needs no server" | "In this project, wants to understand every element in the frontend" |
| "Never edit the generated files" | "Comfortable with React components, new to Git branches" |

A simple test: **would it still be true if someone else opened the project?** Then it's documentation. If it's only true because it's you sitting there, it's personal, and it should follow you to the next project.

But you can also want different things in different projects. Say you have two:

- **In the first, you want to learn.** You're building a website to understand how a frontend works. Claude should show you a draft first, and then explain what each element in it does.
- **In the second, you just want it finished.** It's a small tool you need, and how it works doesn't matter to you. Claude should build it, without teaching you along the way.

The code could be almost the same in both. What's different is what you want out of it. You tell Claude once, and memjoin remembers it for that project.

What an AI should know about you also changes all the time, because you learn new things and change your mind. So memjoin isn't a file you maintain. It adjusts as you work, and you correct it when it's wrong.

It does pick up a few facts about your projects along the way. Don't rely on those. Check the project's own files.

## What it looks like from the inside

Here is one day with memjoin, in three parts. It's the same biology student as before, now writing a small app for charts. The conversation is invented, but the card and the search results are real output.

There are three parts in each drawing besides you: **Claude**, which writes the answers, **memjoin**, which is ordinary code, and the **database**, a file on your own machine where memjoin keeps what it has learned about you.

memjoin connects to Claude Code in two ways. **Hooks** are small commands that Claude Code runs by itself at fixed moments, like when you open a session or send a question. An **MCP server** gives Claude extra tools, so it can look something up in your memory, save something you ask it to, or correct a record. The first part below runs on a hook, so it happens every time. In the second, Claude looks you up itself, because memjoin asks it to.

### 1. You open a session: Claude gets the card

```mermaid
sequenceDiagram
    actor You
    participant Claude
    participant memjoin
    participant Database
    You->>Claude: start a session in the plot-app folder
    memjoin->>Database: get how this person learns, what they study and work on, and this project
    Database-->>memjoin: the notes that fit
    memjoin->>Claude: the card, about ten short lines
    Note over Claude: has read the card<br/>before you type your first word
```

**What is a card?** It's a short summary of you, written for Claude. memjoin makes a new one from the database every time you open a session, and Claude reads it before your first message. It isn't shown to you, but you can print it with `memjoin profile`. You never write it yourself, and it isn't a file you have to keep up to date. It has a fixed set of lines, and a line with nothing to say is left out:

```
┌─ THE CARD ───────────────────────────────────────────────────┐
│  prefs           how you want your answers                   │
│  learning        how you like things explained               │
│  id              the basics, like your language or time zone │
│  now             what you study or work on at the moment     │
│  project here    the project in the folder you opened        │
│  tools           the programs and languages you use          │
│  goal            what you're working toward                  │
│  upcoming        what's coming up, and when                  │
│  tasks           what you have open, paused or finished here │
│  check?          something that may be out of date: ask you  │
└──────────────────────────────────────────────────────────────┘
```

This is the real one for the example user, slightly cut:

```
memjoin · about the user · 2026-11-05 · ids for corrections
prefs: bullet lists over prose (f2)
learning: order example first, then theory (f3) · learns well from diagrams (f4)
now: BSc Biology, Example University (e1, →2028-06) · Genetics course (e2)
project here: plot-app (e5) · +1 other projects (recall)
tools: uses Python in Jupyter notebooks (f6) · uses git for coursework (f7)
goal: aims for a lab research career (f8)
upcoming: field trip to a bird island from 2027-05 (f11, from 2027-05)
```

The small codes are ids. If something is wrong, you tell Claude, and it uses the id to correct the right record. The history is kept.

The card is short on purpose, so it doesn't say what you know about every subject. That comes when you ask about one.

### 2. You ask something: Claude looks up what you know

```mermaid
sequenceDiagram
    actor You
    participant Claude
    participant memjoin
    participant Database
    You->>Claude: "the groups have unequal spread, which test should I use?"
    Claude->>memjoin: what does this person know about this?
    memjoin->>Database: search with Claude's words
    Database-->>memjoin: t-test, has run one without help
    memjoin->>Claude: that, and how you like statistics explained
    Claude->>You: skips what a t-test is, explains why Welch's version fits
```

Claude looks you up before it answers a question or starts on a new topic. This is the question from the top (Welch's test is the t-test made for unequal spread), and this is what Claude got before it wrote the second answer, slightly cut:

```
memjoin · learner context
learn: order example first, then theory (f3) · learns well from diagrams (f4)
statistics: t-test can_apply (concept c1, shown, last 2026-11)
learn[statistics]: detailed explanations in statistics (f5)
misconception (open): read a p-value as the chance the null is true (concept c2)
evidence (concept c1): shown can_apply · unaided · 2026-11-05: "ran a Welch t-test on leaf sizes" (v2)
```

Claude doesn't always think of looking, mostly in the middle of a long conversation. So when your question names a subject memjoin knows, like "what is a p-value?", a hook adds what you know about it by itself.

Until version 0.3.2 it worked the other way around: memjoin searched with your question and sent along whatever matched. You can still choose that.

**The search uses keywords.** Each subject is stored with its name and a few keywords, and memjoin looks for the words Claude searches with. It doesn't understand what they mean. It helps that Claude picks the words: the student wrote "unequal spread", and Claude searched for "statistical test unequal variance groups". It mostly finds the right information, but keyword search isn't perfect.

### 3. That night: memjoin learns from the day

```mermaid
sequenceDiagram
    participant Claude
    participant memjoin
    participant Database
    memjoin->>Claude: here is today's conversation, what is worth remembering?
    Claude->>memjoin: suggestion, "asked which test fits unequal spread"
    Note over memjoin: checks each suggestion<br/>Is it allowed? A password?<br/>An order to the AI?
    memjoin->>Database: stores what passes, with the date and the conversation
    Note over memjoin: refuses the rest and says why
```

Here you can see memjoin's main rule at work:

> The AI may suggest what to remember. Ordinary code decides what is stored, what it means, and what comes back.

Most memories are made here. Claude reads the day's conversation and suggests what to keep. The code goes through the list and refuses what it recognises: passwords, ID numbers, your family and friends, text that tries to give Claude orders. Pasted text is taken out first when it's marked as pasted, which makes it harder for a web page to get into your memory. Filters like these can be fooled, so I wouldn't call it safe, only safer.

Tomorrow's session starts with what was learned today.

The night part needs a little setup to run by itself.

## What memjoin does instead

These are the problems from the Markdown files again, with memjoin's answer to each:

| The problem | What memjoin does |
|---|---|
| It says little about what you know | Each subject has a level, with the evidence behind it |
| The same fact lives in many places | One memory for all your projects |
| It can't tell you why it says something | Every record has its date and conversation, and whether you said it or Claude saw it |
| Changing a line erases the past | The old record stays, marked *ended*, *corrected* or *never true*. Only you can delete one for good |
| Long sessions forget | Claude looks you up again as you ask, and gets the card again when the session has been summed up |

**If you have one project and a handful of preferences, stay with the Markdown file.** It's simpler, you can read all of it, and there's nothing to install. memjoin starts to make sense when you have several projects, when you're learning while you work, or when it matters whether a note is still true.

## Time estimates

memjoin also times your work, because time estimates should be personal too. Two people don't take the same time to finish a task, so the estimate should be adjusted to the person.

```mermaid
sequenceDiagram
    actor You
    participant Claude
    participant memjoin
    participant Database
    You->>Claude: "I'm going to read chapter 3"
    Claude->>memjoin: my guess is 40 minutes
    memjoin->>Database: how long does reading really take this person?
    Database-->>memjoin: earlier guesses and the measured times
    memjoin->>You: the time corrected for you, on your screen only
```

When you start something, like reading a chapter or doing an exercise, Claude writes a one-line guess of how long it will take, like `memjoin: task+ "Read chapter 3" reading 40m`. memjoin measures how long it really took you, also the time you worked away from the chat, and compares it with the guess. Over time it learns how far off the guesses are for you, for each kind of task, and corrects the next one. On your screen, the line turns into `Task: Read chapter 3 · about 1 hour`.

Claude's own work is timed the same way, but kept apart from yours, since Claude is sometimes bad at guessing its own time too.

Claude never sees the corrected number. If it did, it would start leaning on it, and there'd be nothing honest left to correct.

The correction is a separate part, and one line in `config.toml` switches it off (`[estimates] correct = false`). memjoin still measures, but your screen shows Claude's own guess, marked as uncorrected. That's for when Claude's own guesses are good enough for you, and the measurements are how you'd find out.

Showing the corrected time needs a little setup: a display hook in your Claude Code settings.

## How it decides what you know, and why that's too simple

memjoin gives each subject a level: *heard of it*, *understands it*, *can apply it*, *can explain it*. The AI doesn't pick the level. It reports what it saw, and the code works out the rest.

```mermaid
flowchart LR
  A["You ran a Welch t-test<br/>without help"] --> B["Evidence<br/>shown · alone · November"]
  B --> C["Rule in the code"]
  C --> D["t-test: can apply"]
  D -. "why do you think so?" .-> B
```

If you skip a question, nothing is recorded, because silence doesn't mean you didn't know. Code the AI wrote for you doesn't count as something you can do. One mistake doesn't erase what you've shown before.

This is also the part that's furthest from finished. Four steps are a useful start, but real understanding is messier than that, and these are the gaps I know of:

- **Understanding isn't one thing.** You can explain a t-test perfectly and still freeze when you have to choose the right test for real data. You can use Git every day without knowing what a commit is. On my ladder, the person who uses Git daily stands higher than the one who understands it.
- **It depends on the situation.** "Can apply" with the documentation open, or on a whiteboard at an exam? After a good night's sleep, or after eight hours? memjoin writes the same two words.
- **One good moment can be enough.** Today a single piece of evidence lifts you all the way to the level it shows. After I imported my own study history, 100 of the 179 subjects at "can apply" had exactly one piece of evidence at that level.
- **The judge is an AI.** The code applies the rules strictly, but it's Claude that reads the conversation and says "this was done without help". If Claude misreads it, the rules are followed perfectly on a wrong input.
- **It only sees part of you.** Whatever you learn from a book, in a lecture or from a friend is invisible to it, unless you say so.
- **It doesn't know what you've forgotten.** A level stays until something contradicts it. Claude sees a month next to it, but even that can mislead: a lesson you only followed counts as recent too.

So why do it at all? Because the alternative isn't a perfect picture of what you know. It's a sentence in a file, "good at statistics", with no way to ask where it came from. A rough level that can show its evidence can at least be questioned and corrected.

I plan to improve upon this part.

## What I've seen so far

I've used memjoin myself for a few weeks, in my own work and studies. In that time it has given Claude the right facts about me while I worked: what I'm studying, how I like things explained, and what I already know about a subject. It was most useful when it connected something new to a subject I already knew.

I also looked at four things more closely:

- **Finding the right memory.** I tested it with 46 hard questions for the made-up student, and it passed 35 of them. It misses when you use other words than the ones it has stored.
- **Turning conversations into memories.** From 24 short test conversations, it stored all 20 things it should, and none of them twice. It also stored 6 things nobody asked for.
- **More data.** memjoin worked well while there was little in it. Then I added nearly 900 pieces of evidence from my own studies. Searching was still fast, but Claude got too many lines that weren't relevant. So now Claude looks things up itself, and in my test that cut them from 196 to 12 ([the numbers](../README.md#choose-how-claude-gets-your-records)).
- **Clearing up misunderstandings.** I asked about things I had once got wrong. With memjoin's note about it, Claude cleared up the mistake in 16 of 19 answers, without it in 1 of 19. My questions named the subject directly, so this is the best case.

## A few more things to know

- **It depends on Claude looking.** Before I asked it to, Claude looked something up in only about 14 % of my sessions. Now it mostly does when you ask a question, but less in the middle of a long conversation, and it varies between models. A subject you only hint at can still be missed.
- **It's only been used on Windows, with Claude Code.** I don't know how well it fits another setup, or another person.

## Why I'm building this

memjoin is still at an early stage. The levels are too simple, and the search misses things. But I don't think you should have to introduce yourself every time you want to learn something. An AI that teaches you should start from what you already know, and you should be able to ask it how it knows.
