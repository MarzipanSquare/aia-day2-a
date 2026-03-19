# Enterprise AI Accelerator - Day 2 - Part 1

## AI Agents ##

These instructions will guide you through configuring a GitHub Codespaces environment that you can use to do the labs. 

<br><br>

**1. Click on the button below to start a new codespace from this repository.**

Click here ➡️  [![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/skillrepos/aia-day2-a?quickstart=1)

<br><br>

**2. Then click on the option to create a new codespace.**

![Creating new codespace from button](./images/aia-2-1.png?raw=true "Creating new codespace from button")

This will run for a long time while it gets everything ready.

After the initial startup, it will run a script to setup the python environment and install needed python pieces. This will take several more minutes to run. It will look like this while this is running.

![Final prep](./images/aia2a16.png?raw=true "Final prep")

The codespace is ready to use when you see a prompt like the one shown below in its terminal. You will need to hit *Enter* to get a prompt back.

![Ready to use](./images/aia2a15.png?raw=true "Ready to use")

<br><br>

**3. Run the *warm-up* script for faster LLM interactions.**

```
python scripts/warmup.py --embed --keep-alive 300m --auto-pull  &
```

![Run warmup script](./images/aia2a14.png?raw=true "Run warmup script")

<br><br>

**4. Open up the *labs.md* file so you can follow along with the labs.**
You can either open it in a separate browser instance or open it in the codespace. 

![Opening labs](./images/aia-2-7.png?raw=true "Opening labs")

<br>

**Now, you are ready for the labs!**

<br><br>

**NOTE: If your codespace times out and you need to reopen it**

1. Go to https://github.com/your_github_userid/codespaces
2. Find the codespace in the list, right-click, and select *Open in browser*
3. Repeat the step from the main section (#4) above to run the warmup script again.

---

## License and Use

These materials are provided as part of the **Enterprise AI Accelerator Workshop** conducted by **TechUpSkills (Brent Laster)**.

Use of this repository is permitted **only for registered workshop participants** for their own personal learning and
practice. Redistribution, republication, or reuse of any part of these materials for teaching, commercial, or derivative
purposes is not allowed without written permission.

© 2025 TechUpSkills / Brent Laster. All rights reserved.



