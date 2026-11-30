# YouTube upload

YouTube: https://youtu.be/IFIL-WXEPYE
Video file: `af-demo-pitch.mp4` (1920×1080, 5:42). Captions: `af-demo-pitch.srt`, uploaded as English subtitles.

---

## Title

AutonomousFrontier: Giving AI Research Agents a Memory (Claude Code + Codex on AWS Trainium and NVIDIA DGX)

Shorter alternatives:
- My AI Agent Ran a Month of ML Experiments on AWS Trainium. Here's the Memory It Kept.
- AutonomousFrontier: SQL Memory for Autonomous ML Research

---

## Description

I spent a month letting coding agents run language-model training experiments around the clock on AWS Trainium2. They tried hundreds of ideas. The longer it ran, the clearer one problem became: what had been tried, what worked and what failed ended up buried in logs and notes, and each new session started half-blind.

So I built AutonomousFrontier. It gives Claude Code and Codex one shared memory, a SQLite database that records every run's settings, code changes, logs and scores. Before trying anything new, the agent asks that memory what has already been done. My feedback as the human researcher sits at the top of every session, and it stays in force until I switch it off.

This video walks through the idea and then a live session on real hardware: an NVIDIA DGX (GB10) and an AWS trn2.3xlarge, both driven from a Mac.

In the video:
- Why the agent's memory lives in SQL instead of Markdown notes
- Install, workspace setup and checking both machines
- Giving the agent human feedback it has to follow
- Handing Claude Code a goal and watching it query its memory, change the code and run experiments
- Session records: which agent, which version, which goal, and what it achieved
- Long runs that don't burn tokens while you wait
- A shareable Table of Knowledge distilled from a month of Trainium runs
- Using the same memory from Claude Desktop or the Codex app over MCP
- Porting CUDA training code to Trainium, and a Trainium-only slowdown caught live

The framework is open source under Apache 2.0. Bring your own data and your own hardware.

📄 Research paper: https://www.dlyog.com/papers/AutonomousFrontierSQLMemory
💻 Open-source framework: https://github.com/dlyog/af-research-v2
🌐 DLYog Lab: https://www.dlyog.com

---

Chapters
0:00 Why agents lose their history
0:43 Memory in SQL, not Markdown
1:30 A month of experiments on AWS Trainium
1:47 Live demo begins
1:52 Install and set up a workspace
2:12 Human feedback comes first
2:25 Baseline run on the DGX
2:46 Claude Code takes the goal
3:23 Every session on the record
3:37 Waiting without burning tokens
4:08 A Table of Knowledge you can share
4:26 Claude Desktop and Codex over MCP
4:41 From CUDA to Trainium
4:56 Observability catches a Trainium-only issue
5:23 Open source from DLYog Lab

---

Human Conceptualized, AI Assisted.
The research idea, the experiments and the direction are mine. AI tools were used to write code, run experiments, analyse results, and produce parts of this video, including the narration voice. AI can make mistakes. Please validate any result independently before relying on it, and read the paper and the repository for the full evidence and its limits.

Created by Tarun Kumar Chawdhury, DLYog Lab Research Services LLC.

#AI #MachineLearning #AWSTrainium #ClaudeCode #Codex #AutonomousResearch #OpenSource #LLM

---

## Upload settings checklist

- **Altered or synthetic content:** Yes. The narration voice is AI-generated.
- **Audience:** Not made for kids
- **Category:** Science & Technology
- **Subtitles:** upload `af-demo-pitch.srt` (English)
- **Tags:** AutonomousFrontier, AI research agents, Claude Code, Codex, AWS Trainium, Trainium2, NVIDIA DGX, GB10, SQLite, experiment tracking, MCP, LLM training, autoresearch, DLYog Lab
- **Thumbnail text idea:** "My AI agent's memory" over a Control Center screenshot
- Paper and repo links are filled in above; paste the Description section into YouTube once the repo is public.
