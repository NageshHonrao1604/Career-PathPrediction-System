def get_career_details(predicted_role):
    """
    Returns the recommended track, courses, and action plan based on the predicted career.
    Uses IF-ELIF branching as requested in the workflow to parse the job role.
    """
    # Normalize input string
    role = predicted_role.strip()
    
    # Initialize response structures
    track = ""
    courses = []
    action_plan = []
    
    # 1. Applications Developer
    if role == "Applications Developer":
        track = "Desktop & Enterprise Application Development"
        courses = [
            "C# & .NET Core Developer Masterclass (Udemy)",
            "Java Enterprise Edition (EE) Full Course (Coursera)",
            "Design Patterns & Software Architecture (Pluralsight)"
        ]
        action_plan = [
            "Master an object-oriented language like C# or Java.",
            "Learn database integration using ORMs like Entity Framework or Hibernate.",
            "Understand Software Design Patterns (Singleton, Factory, MVC) to build maintainable apps.",
            "Build 2-3 desktop or standalone enterprise applications and publish them on GitHub."
        ]
        
    # 2. CRM Technical Developer
    elif role == "CRM Technical Developer":
        track = "Enterprise CRM Systems Development"
        courses = [
            "Salesforce Certified Administrator & Developer Course (Trailhead)",
            "Microsoft Dynamics 365 Customization and Configuration (Coursera)",
            "Apex Programming & Salesforce LWC Developer Bootcamp (Udemy)"
        ]
        action_plan = [
            "Learn cloud CRM fundamentals (Salesforce, Microsoft Dynamics, HubSpot).",
            "Master database queries (SOQL/SOSL) and backend CRM logic (Apex/C#).",
            "Learn to build custom CRM frontend components (Lightning Web Components).",
            "Complete a Salesforce developer certification (Platform Developer I)."
        ]
        
    # 3. Database Developer
    elif role == "Database Developer":
        track = "Data Engineering & Database Management"
        courses = [
            "Complete SQL Bootcamp: Go from Zero to Hero (Udemy)",
            "NoSQL Database Development with MongoDB (Coursera)",
            "Database Administration & Query Optimization (edX)"
        ]
        action_plan = [
            "Master advanced SQL querying, including joins, subqueries, and window functions.",
            "Learn database normalization, indexing strategies, and query plan optimization.",
            "Gain practical exposure to NoSQL databases like MongoDB, Cassandra, or Redis.",
            "Build database schemas, write stored procedures, and design ETL pipelines."
        ]
        
    # 4. Mobile Applications Developer
    elif role == "Mobile Applications Developer":
        track = "Mobile App Design & Development"
        courses = [
            "Flutter & Dart: The Complete Guide (Udemy)",
            "iOS & Swift App Development Bootcamp (Coursera)",
            "Android Kotlin Developer NanoDegree (Udacity)"
        ]
        action_plan = [
            "Master a mobile development framework (Flutter/React Native for cross-platform, or Swift/Kotlin for native).",
            "Learn mobile UI/UX principles, adaptive layouts, and native device feature integration (GPS, camera).",
            "Understand mobile state management patterns (Provider, BLoC, Redux).",
            "Build at least two mobile applications and deploy them to Google Play or Apple App Store."
        ]
        
    # 5. Network Security Engineer
    elif role == "Network Security Engineer":
        track = "Cybersecurity & Network Infrastructure"
        courses = [
            "CompTIA Security+ Certification Course (Coursera)",
            "Cisco CCNA 200-301 Complete Course (Udemy)",
            "Practical Ethical Hacking & Penetration Testing (TCM Academy)"
        ]
        action_plan = [
            "Learn the OSI model, subnetting, TCP/IP protocols, and routing/switching principles.",
            "Understand security appliances: Firewalls, IDS/IPS, VPN tunnels, and proxy servers.",
            "Get certified: start with CompTIA Network+ and Security+, followed by CCNA Security.",
            "Set up virtual home labs (GNS3, Cisco Packet Tracer) to simulate network security attacks and defenses."
        ]
        
    # 6. Software Developer
    elif role == "Software Developer":
        track = "Generalist Software Engineering"
        courses = [
            "Data Structures & Algorithms: Java/Python (Coursera)",
            "Git & GitHub Complete Guide: Version Control (Udemy)",
            "Clean Code & Refactoring Masterclass (Pluralsight)"
        ]
        action_plan = [
            "Develop strong fundamentals in Data Structures (Arrays, Trees, Graphs) and Algorithms (Sorting, Searching).",
            "Learn Git for version control and collaborative software development workflows.",
            "Practice writing clean, readable, and dry code by studying 'Clean Code' principles.",
            "Work on a variety of personal coding projects, contributing to open-source where possible."
        ]
        
    # 7. Software Engineer
    elif role == "Software Engineer":
        track = "Distributed Systems & Scalable Architecture"
        courses = [
            "System Design Fundamentals & High-Scale Systems (Educative)",
            "Distributed Systems and Microservices Bootcamp (Udemy)",
            "Introduction to Computer Science: CS50 (edX/Harvard)"
        ]
        action_plan = [
            "Gain deep knowledge of computer systems, networks, operating systems, and scaling.",
            "Master system design patterns: horizontal scaling, load balancing, caching, and message queues.",
            "Learn microservice architectures and containerization tools like Docker and Kubernetes.",
            "Solve high-complexity algorithmic challenges on platforms like LeetCode or HackerRank."
        ]
        
    # 8. Software Quality Assurance (QA) / Testing
    elif role == "Software Quality Assurance (QA) / Testing":
        track = "Software Quality, Testing, & Automation"
        courses = [
            "Selenium WebDriver with Java: Test Automation Bootcamp (Udemy)",
            "ISTQB Certified Tester Foundation Level (CTFL) Course (Coursera)",
            "Automation Testing with Cypress and Postman for API Testing (Udemy)"
        ]
        action_plan = [
            "Learn the fundamentals of the Software Testing Life Cycle (STLC) and bug reporting.",
            "Master manual testing strategies: unit testing, integration testing, regression testing.",
            "Transition into automation testing by learning a tool (Selenium, Cypress, Playwright) and a scripting language.",
            "Learn API testing using Postman and integrate automated tests into a CI/CD pipeline."
        ]
        
    # 9. Systems Security Administrator
    elif role == "Systems Security Administrator":
        track = "Systems Administration & IT Security Operations"
        courses = [
            "Linux System Administration and Security Bootcamp (Udemy)",
            "Active Directory and Group Policy Management (Pluralsight)",
            "CompTIA Security+ Exam Prep Course (Coursera)"
        ]
        action_plan = [
            "Master system administration on both Windows Server and Linux (RHEL, Ubuntu Server).",
            "Understand Identity and Access Management (IAM), Active Directory, and Group Policy Objects (GPOs).",
            "Learn bash scripting or PowerShell to automate routine system security audits.",
            "Study patch management, backup recovery, and compliance frameworks (ISO 27001, SOC2)."
        ]
        
    # 10. Technical Support
    elif role == "Technical Support":
        track = "IT Support Operations & Customer Solutions"
        courses = [
            "Google IT Support Professional Certificate (Coursera)",
            "CompTIA A+ Certification Prep (Udemy)",
            "ITIL 4 Foundation Certification Course (edX)"
        ]
        action_plan = [
            "Understand hardware troubleshooting, operating systems installation, and command-line interfaces.",
            "Develop excellent communication skills, empathy, and active listening for customer interactions.",
            "Learn ticketing systems (Jira, ServiceNow, Zendesk) and customer management portals.",
            "Understand IT service management principles through ITIL foundation studies."
        ]
        
    # 11. UX Designer
    elif role == "UX Designer":
        track = "User Interface & Experience (UI/UX) Design"
        courses = [
            "Google UX Design Professional Certificate (Coursera)",
            "Figma UI/UX Design Masterclass (Udemy)",
            "User Research & Usability Testing Bootcamp (Interaction Design Foundation)"
        ]
        action_plan = [
            "Master design tools, primarily Figma, Sketch, or Adobe XD.",
            "Learn user research methods: creating user personas, conducting interviews, and mapping journeys.",
            "Understand information architecture, wireframing, low/high-fidelity prototyping, and grid layouts.",
            "Build a stunning design portfolio showcasing 2-3 complete case studies demonstrating design thinking."
        ]
        
    # 12. Web Developer
    elif role == "Web Developer":
        track = "Modern Full-Stack Web Development"
        courses = [
            "The Complete Web Developer Bootcamp: HTML, CSS, JS (Udemy)",
            "React - The Complete Guide (with Next.js) (Udemy)",
            "Node.js Backend Developer Course: Express & SQL/MongoDB (Coursera)"
        ]
        action_plan = [
            "Become proficient in core frontend web languages: HTML5, CSS3, and modern JavaScript (ES6+).",
            "Master a modern frontend framework/library: React.js, Vue.js, or Angular.",
            "Learn server-side scripting (Node.js, Python Django, or PHP) and database interaction.",
            "Create responsive web layouts, secure authentication systems, and deploy websites (Vercel, Netlify, AWS)."
        ]
    
    # Fallback default
    else:
        track = "General IT & Software Track"
        courses = [
            "Introduction to Computer Science & Programming (MIT edX)",
            "Google IT Automation with Python Professional Certificate (Coursera)"
        ]
        action_plan = [
            "Identify your specific areas of interest within technology (programming, data, design, security).",
            "Build strong baseline programming skills in a versatile language like Python.",
            "Participate in technology hackathons or workshops to gain hands-on experience."
        ]
        
    return {
        'role': role,
        'track': track,
        'courses': courses,
        'action_plan': action_plan
    }
