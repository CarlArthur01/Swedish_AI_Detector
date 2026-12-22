# Error analysis

## BERT trained on riksdag, human test texts: 4 of 80 flagged by at least one of the 3 models
- rd-H70932-4-human (flagged by 2/3): Fru talman! Vi behandlar nu kulturutskottets betänkande KrU4 Säkerhetsarbetet i de statliga centralmuseernas samlingsförvaltning. Den 1 augusti 2017 trädde lagen som reglerar offentligt styrda museer i kraft. I den lagen fastställs att museerna ska bidra till samhället och dess utveckling genom att 
- rd-H70985-78-human (flagged by 2/3): Fru talman! Sverige är ett av Europas viktigaste gruvländer. Tillsammans med stål- och metallverken utgör gruvnäringen en stor del av den svenska exportindustrin. Gruvnäringen är också Sveriges äldsta industriella verksamhet. Bland annat hade Persberg i mitt hemlän gruvdrift från medeltiden fram til
- rd-H50976-13-human (flagged by 1/3): Herr talman! Sveriges lagstiftning och regelverk vad gäller export av krigsmateriel kodifierades i början av 90-talet. Det finns alltså en väl etablerad praxis och principer som har väglett tillståndsprövningen för utförsel av krigsmateriel under ett drygt kvartssekel. Det är viktigt att kontrollen 
- rd-H60964-77-human (flagged by 1/3): Fru talman! I dag ska vi debattera kulturutskottets betänkande KrU7 om kulturarvsfrågor. Vi lever i en tid som präglas av existentiella frågor om identitet, tradition, arv och kultur. Vad måste vi minnas? Vad får vi inte glömma? Vilka röster från det förflutna ska vi lyfta fram? Nyligen firade vi de

## BERT trained on riksdag, human other-genre texts: 73 of 77 flagged by at least one of the 3 models
- samhällsvetenskap: 25/25
- naturvetenskap: 11/13
- humaniora och konst: 12/13
- medicin och hälsa: 13/13
- teknik: 12/13

## BERT trained on abstract, human test texts: 4 of 77 flagged by at least one of the 3 models
- samhällsvetenskap: 2/25
- naturvetenskap: 0/13
- humaniora och konst: 0/13
- medicin och hälsa: 2/13
- teknik: 0/13
- diva-1183923-human (flagged by 1/3): Läsförståelse är en förmåga som är nödvändig för att kunna ta del av information och verka i samhället. På grund av den snabba tekniska utvecklingen förmedlas allt mer information via digitala medier vilket medför att kraven på läsförmågan numera även omfattar digitalt läsande. En konsekvens av denn
- diva-1212460-human (flagged by 1/3): Syftet med studien var att beskriva arbetsterapeuters erfarenheter av arbete med klienter i arbetsför ålder med långvarig smärta inom primärvård. För att besvara syftet valde författarna att använda en kvalitativ metod med intervju för datainsamling. Tio arbetsterapeuter verksamma inom primärvård in
- diva-1212488-human (flagged by 1/3): Syftet med studien var att beskriva manliga sjuksköterskors upplevelser att vara man och sjuksköterska i hälso- och sjukvård. Litteraturstudien utfördes med en induktiv ansats där forskning och litteratur på området sammanställdes. En sökning av relevanta studier gjordes i två olika databaser och re
- diva-1240215-human (flagged by 1/3): Det finns ett behov av att kunna arbeta distribuerat eftersom det är kostsamt och tidsödande att resa till varandra, det är drivkraften som ligger till grund för framtagandet av de digitala verktyg för kommunikation och utveckling som finns tillgängliga för distribuerade systemutvecklingsprojekt ida

## BERT trained on abstract, human other-genre texts: 2 of 80 flagged by at least one of the 3 models
- rd-H609112-2-human (flagged by 1/3): Fru talman! Jag vill tacka ministern för svaret. Jag har frågat ministern om det är rimligt att staten kan stjäla mark av enskilda medborgare utan att ge marknadsmässig ersättning. Jag har ställt frågan utifrån ett fall som just nu pågår i Umeå. Men det här har hänt på andra ställen, framför allt i 
- rd-H709111-6-human (flagged by 1/3): Fru talman! När jag lämnar in en interpellation till riksdagen för att ställa en fråga till ett statsråd gör jag det med en seriös ingång i debatten. Jag tycker att det är bekymmersamt att migrations- och justitieministern inte kan bemöta interpellanten med samma ambition om respekt och seriositet u

## LR, 25-word excerpts: missed AI texts vs AI marker words in the excerpt
- riksdag, with an AI marker: 666 excerpts, 20% missed
- riksdag, without an AI marker: 54 excerpts, 39% missed
- missed (gemini -> gemma): Fru talman! Det är med en stor stolthet och en stark övertygelse om ordning och reda som jag idag ställer mig här för att tala
- missed (gemini -> gemma): Fru talman! Det är med stor stolthet och en djup känsla av ansvar jag idag fårn ta till orden för att tala om en av
- missed (gemini -> gemma): Fru talman! Det är med en blandning av djup oro och fast beslutsamhet som jag idag tar till orden för att tala om Riksrevisionens rapport
- missed (gemini -> gemma): Fru talman! Det är med stor entusiasm och en djup övertygelse om vår tids viktigaste uppdrag som jag idag vill tala om behovet av en
- abstract, with an AI marker: 648 excerpts, 17% missed
- abstract, without an AI marker: 45 excerpts, 71% missed
- missed (gemini -> gemma): Denna uppsats undersöker gymnasieelevers erfarenheter av kamratrespons i svenskämnet med utgångspunkt i citatet att man utvecklar sitt arbete när man har ett bollplank. Syftet är
- missed (gemini -> gemma): Syftet med denna litteraturstudie är att undersöka och jämföra effekterna av motorisk kontrollträning jämfört med generell träning vid behandling av ospecifik ländryggssmärta. Ospecifik ländryggssmärta är
- missed (gemini -> gemma): Syftet med denna studie är att undersöka arbetsterapeuters erfarenheter av att arbeta med klienter i arbetsför ålder som lider av långvarig smärta inom primärvården. Trots
- missed (gemini -> gemma): Syftet med denna litteraturstudie är att undersöka och belysa erfarenheterna av att arbeta som manlig sjuksköterska inom hälso- och sjukvården. Genom att sammanställa befintlig forskning

## Texts that open with a formula (all splits)
- riksdag, '(Fru|Herr) talman! Det är med ': {'human': 0, 'gemini': 9, 'gemma': 245, 'mistral': 6}
- abstract, 'Syftet med ': {'human': 90, 'gemini': 16, 'gemma': 90, 'mistral': 0}
