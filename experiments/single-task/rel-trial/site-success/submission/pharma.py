"""Domain features for drug development.

This is a small, deliberately approximate, hand-written lexicon. Dates here
are *eras of clinical use of the drug*, e.g. first major-market approval,
not outcomes or end dates of any studies. There is only one entry per
medicine, irrespective of how many indications/trials. Many drugs, uses,
countries etc. are missing; 'not found' is not a statement of non-efficacy.
"""
import re
from functools import lru_cache
import numpy as np
import pandas as pd


# year therapeutic-area medicine[,aliases] ...
# Older medicines are binned. Used only from the year AFTER the date.
LEXICON = '''
1990 cyto cyclophosphamide vincristine methotrexate cisplatin carboplatin fluorouracil,5fu doxorubicin daunorubicin bleomycin busulfan melphalan cytarabine idarubicin mercaptopurine etoposide prednisone dexamethasone vinblastine interferon mitomycin lomustine ifosfamide
1990 hormone tamoxifen leuprolide goserelin
1995 hormone bicalutamide anastrozole,arimidex
1997 hormone letrozole,femara
1999 hormone exemestane,aromasin
2002 hormone fulvestrant,faslodex
2008 hormone degarelix
2011 hormone abiraterone,zytiga
2012 hormone enzalutamide,mdv3100,xtandi
2018 hormone apalutamide,arn509
2019 hormone darolutamide
1996 cyto paclitaxel,taxol docetaxel,taxotere gemcitabine,gemzar irinotecan vinorelbine fludarabine topotecan
1997 lymph rituximab,rituxan,mabthera
1998 her trastuzumab,herceptin
1998 cyto capecitabine,xeloda
1999 cyto temozolomide,temodar
2001 lymph alemtuzumab,campath
2001 cyto oxaliplatin
2001 kinase imatinib,gleevec,glivec,sti571
2002 cyto mitoxantrone
2003 egfr gefitinib,iressa,zd1839
2003 myeloma bortezomib,velcade,ps341
2004 angio bevacizumab,avastin
2004 egfr cetuximab,erbitux,c225 erlotinib,tarceva,osi774
2004 cyto azacitidine pemetrexed,alimta
2005 myeloma lenalidomide,revlimid,cc5013 thalidomide
2005 angio sorafenib,nexavar
2005 cyto abraxane,abi007
2006 egfr panitumumab,vectibix
2006 kinase dasatinib,sprycel,bms354825
2006 angio sunitinib,sutent,su011248
2006 cyto decitabine
2007 her lapatinib,tykerb,gw572016
2007 cyto ixabepilone
2007 kinase nilotinib,tasigna temsirolimus,cci779
2008 cyto bendamustine
2009 kinase everolimus,rad001,afinitor
2009 lymph ofatumumab
2009 angio pazopanib,votrient,gw786034
2010 cyto cabazitaxel eribulin,e7389
2010 bone denosumab,prolia,xgeva
2011 checkpoint ipilimumab,yervoy
2011 kinase crizotinib,xalkori,pf02341066 vemurafenib,zelboraf ruxolitinib,incb018424,jakafi
2011 lymph brentuximab,adcetris,sgn35
2012 angio axitinib,ag013736,inlyta regorafenib,stivarga cabozantinib,xl184 aflibercept,eylea
2012 kinase bosutinib ponatinib
2012 myeloma carfilzomib,kyprolis
2013 egfr afatinib,bibw2992,gilotrif
2013 kinase dabrafenib,tafinlar trametinib,mekinist,gsk1120212 ibrutinib,imbruvica,pci32765
2013 lymph obinutuzumab,ga101,ro5072759,gazyva
2013 her pertuzumab,perjeta emtansine,tdm1,kadcyla
2013 myeloma pomalidomide,pomalyst
2014 checkpoint pembrolizumab,mk3475,keytruda,lambrolizumab nivolumab,opdivo,bms936558,ono4538
2014 angio ramucirumab,imc1121b,cyramza
2014 kinase idelalisib,gs1101 ceritinib
2014 lymph blinatumomab
2014 parp olaparib,lynparza
2015 kinase palbociclib,pd0332991,ibrance cobimetinib alectinib,alecensa
2015 egfr osimertinib,azd9291,tagrisso
2015 angio lenvatinib,lenvima,e7080
2015 myeloma daratumumab,darzalex elotuzumab ixazomib,mln9708
2015 cyto trifluridine,tas102 trabectedin
2016 checkpoint atezolizumab,tecentriq,mpdl3280a
2016 lymph venetoclax,abt199,gdc0199
2016 parp rucaparib
2017 checkpoint avelumab,msb0010718c,bavencio durvalumab,medi4736,imfinzi
2017 kinase ribociclib,lee011,kisqali abemaciclib,ly2835219,verzenio midostaurin brigatinib neratinib,hki272 acalabrutinib,acp196
2017 lymph inotuzumab
2017 parp niraparib,zejula
2018 checkpoint cemiplimab,regn2810
2018 kinase lorlatinib binimetinib,mek162 encorafenib gilteritinib larotrectinib
2018 egfr dacomitinib,pf00299804
2018 parp talazoparib,bmn673
2019 kinase alpelisib,byl719 entrectinib erdafitinib zanubrutinib
2019 her deruxtecan,ds8201,enhertu
2019 lymph polatuzumab
2019 myeloma selinexor,kpt330
2020 kinase selpercatinib,loxo292 avapritinib pemigatinib selumetinib,azd6244 pralsetinib
2020 her tucatinib margetuximab
2020 cyto sacituzumab
2020 myeloma isatuximab belantamab
1998 tnf etanercept,enbrel infliximab,remicade
2002 tnf adalimumab,humira
2001 autoimmune anakinra
2005 autoimmune abatacept,orencia,bms188667
2008 tnf certolizumab,cimzia,cdp870
2009 tnf golimumab,simponi
2009 autoimmune tocilizumab,actemra canakinumab,ilaris,acz885
2009 il ustekinumab,stelara
2011 autoimmune belimumab,benlysta
2012 jak tofacitinib,cp690550,cp690,xeljanz
2014 autoimmune apremilast,otezla,cc10004 vedolizumab,entyvio,mln0002
2015 il secukinumab,cosentyx,ain457
2016 il ixekizumab,taltz,ly2439821
2017 il guselkumab,tremfya brodalumab,siliq
2017 jak baricitinib,olumiant,ly3009104
2017 autoimmune sarilumab,kevzara,sar153191 dupilumab,dupixent,regn668,sar231893
2018 il tildrakizumab
2019 il risankizumab,skyrizi,bi655066,abbv066
2019 jak upadacitinib,rinvoq,abt494
2020 jak filgotinib,glpg0634
1995 ms glatiramer,copaxone
2004 ms natalizumab,tysabri
2010 ms fingolimod,gilenya,fty720 dalfampridine
2012 ms teriflunomide,aubagio
2013 ms fumarate,tecfidera,bg12,bg00012
2017 ms ocrelizumab,ocrevus cladribine,mavenclad
2019 ms siponimod,baf312
2020 ms ozanimod,rpc1063,zeposia
1999 neuro levodopa carbidopa donepezil,aricept risperidone,risperdal olanzapine,zyprexa citalopram fluoxetine paroxetine sertraline venlafaxine bupropion quetiapine haloperidol clozapine topiramate lamotrigine gabapentin carbamazepine sumatriptan zolmitriptan riluzole baclofen
2003 neuro escitalopram memantine aripiprazole rivastigmine modafinil ziprasidone levetiracetam
2005 neuro duloxetine pregabalin rasagiline rotigotine
2007 neuro paliperidone lisdexamfetamine,spd489
2008 neuro desvenlafaxine lacosamide
2010 neuro lurasidone eslicarbazepine
2013 neuro vortioxetine,aa21004 perampanel,e2007
2015 neuro brexpiprazole,opc34712 cariprazine safinamide
2017 neuro valbenazine,nbi98854 deutetrabenazine,sd809
2018 cgrp erenumab fremanezumab,tev48125 galcanezumab,ly2951742
2019 neuro esketamine solriamfetol,jzp110
2019 cgrp ubrogepant
2020 cgrp rimegepant,bhv3000 eptinezumab
1999 glycemic metformin insulin pioglitazone rosiglitazone glimepiride glibenclamide glyburide
2000 glycemic glargine,lantus
2004 glycemic detemir glulisine
2005 glp exenatide,byetta
2006 glycemic sitagliptin,januvia
2007 glycemic vildagliptin
2009 glycemic saxagliptin
2009 glp liraglutide,victoza
2011 glycemic linagliptin,bi1356,tradjenta
2012 glycemic alogliptin,syr322 degludec,tresiba,nn1250
2012 sglt dapagliflozin,farxiga,bms512148
2013 glp lixisenatide,ave0010
2013 sglt canagliflozin,invokana
2014 sglt empagliflozin,jardiance,bi10773
2014 glp dulaglutide,trulicity,ly2189265 albiglutide
2017 sglt ertugliflozin
2017 glp semaglutide,ozempic
1999 pressure lisinopril ramipril losartan valsartan amlodipine metoprolol telmisartan irbesartan candesartan atenolol hydrochlorothiazide spironolactone carvedilol
1999 lipid atorvastatin,lipitor simvastatin pravastatin lovastatin fenofibrate
2003 lipid ezetimibe rosuvastatin,crestor pitavastatin
2003 pressure olmesartan eplerenone
2007 pressure aliskiren
2015 pressure sacubitril,lcz696,entresto
2015 lipid evolocumab,amg145,repatha alirocumab,regn727,sar236553,praluent
2020 lipid inclisiran bempedoic
1999 clot aspirin heparin warfarin enoxaparin clopidogrel,plavix alteplase
2008 clot dabigatran,pradaxa rivaroxaban,xarelto
2009 clot prasugrel
2010 clot ticagrelor,brilinta
2011 clot apixaban,eliquis edoxaban,du176b
1999 lung albuterol,salbutamol montelukast,singulair fluticasone salmeterol budesonide formoterol ipratropium beclomethasone,beclometasone
2002 lung tiotropium,spiriva
2003 lung omalizumab,xolair
2009 lung indacaterol
2010 lung roflumilast
2011 lung pirfenidone
2012 lung ivacaftor,vx770,kalydeco aclidinium
2013 lung olodaterol vilanterol,gw642444 umeclidinium,gsk573719
2014 lung nintedanib,bibf1120,ofev
2015 lung lumacaftor,vx809,orkambi mepolizumab,nucala
2016 lung reslizumab
2017 lung benralizumab,fasenra
2018 lung tezacaftor,vx661
2019 lung elexacaftor,vx445,trikafta
1998 hiv ritonavir zidovudine lamivudine abacavir efavirenz
2003 hiv tenofovir,tdf lopinavir emtricitabine atazanavir
2006 hiv darunavir
2007 hiv raltegravir maraviroc
2008 hiv etravirine
2011 hiv rilpivirine
2012 hiv elvitegravir cobicistat,gs9350
2013 hiv dolutegravir
2015 hiv alafenamide,taf
2018 hiv bictegravir
1999 hcv ribavirin
2001 hcv peginterferon
2011 hcv telaprevir boceprevir
2013 hcv sofosbuvir,gs7977,sovaldi simeprevir,tmc435
2014 hcv ledipasvir,gs5885,harvoni daclatasvir,bms790052 ombitasvir,abt267 paritaprevir,abt450 dasabuvir,abt333
2016 hcv velpatasvir,gs5816 grazoprevir elbasvir
2017 hcv voxilaprevir glecaprevir pibrentasvir
1999 inf oseltamivir acyclovir azithromycin amoxicillin ciprofloxacin vancomycin fluconazole levofloxacin moxifloxacin ceftriaxone
2005 inf entecavir
2018 inf baloxavir
2020 inf remdesivir,gs5734
2006 eye ranibizumab,lucentis
1999 eye latanoprost timolol
2001 eye bimatoprost
2003 misc tadalafil
1999 misc sildenafil omeprazole ibuprofen naproxen acetaminophen celecoxib oxycodone hydrocodone fentanyl tramadol naloxone naltrexone morphine botox,onabotulinumtoxina testosterone estradiol progesterone levonorgestrel levothyroxine somatropin mesalamine cyclosporine tacrolimus sirolimus epoetin filgrastim
2004 misc pegfilgrastim darbepoetin cinacalcet solifenacin bosentan
2006 misc lubiprostone
2007 misc eculizumab ambrisentan
2012 misc linaclotide mirabegron pasireotide teduglutide
2013 misc macitentan riociguat
2015 misc selexipag
2017 misc emicizumab nusinersen
2018 misc patisiran,alnttr02 elagolix
2019 misc tafamidis luspatercept
2020 misc relugolix,tak385
1999 misc diclofenac lansoprazole octreotide lanreotide prednisolone triamcinolone imiquimod pantoprazole tobramycin minocycline ondansetron mifepristone lidocaine azathioprine isotretinoin enalapril dalteparin itraconazole
2002 misc valganciclovir rabeprazole esomeprazole voriconazole adefovir
2004 misc vardenafil
2009 misc dexlansoprazole tolvaptan
2014 misc vonoprazan,tak438
2018 misc fostamatinib
1999 inf metronidazole meropenem tazobactam
2015 inf avibactam
2002 neuro atomoxetine zonisamide
2015 myeloma panobinostat,lbh589
2011 kinase vandetanib,zd6474
1999 cyto epirubicin
2006 cyto vorinostat clofarabine
2003 bone teriparatide ibandronate risedronate alendronate
2005 lung ciclesonide
2012 lung glycopyrronium,nva237,qva149
2011 pressure azilsartan,tak491
'''

def make_lexicon():
    info = {}
    for ln in LEXICON.strip().splitlines():
        y, group, *drugs = ln.split()
        for drug in drugs:
            names = drug.split(',')
            for name in names:
                info[name] = (int(y),group,names[0])
    return info


INFO = make_lexicon()
# Match experimental compounds as well as products in the lexicon.
_SUFFIXES = '''
aciclib afil alase amide amivir apine asept asone atacel atide azepine azide azole bactam bital
bociclib brutinib butin buvir caftor caine cainide campthecin cepin cept ciclib ciclovir ciguat
citabine citinib cizine clovir cogene coxib cyclin cycline dasin dipine dopa dostat dronate entan
eptin etine fenac fenib fenidone fenone feron fexor fiban fibrate filgrastim floxacin flozin flurane
formine fosine fovir fumarate gatran genicel gepant gesterone gestrel gliflozin glinide gliptin
glitazar glitazone glutide golix grastim grel grelor ibant icin ifen imab imod inecin inib inostat
irine ixibat kinaseinhibitor laner leucel leukin limus liptin lisib lone lostat lukast lumab
lutamide mab mersen metinib mide mycin nacin navir nazole nercept nib ociguat odopa ogrel olizumab
olol ostim oterol otide oxaban oxetine oxime pamil paratide parib parin parsen parvovec paxar penem
pentin peptide peridone perisone pine pirone pitant pivirine pivoxil plase plasminogen platide
platin plican pram prazan prazole prednol previr pride pril pristin pristone prost pyridone rabine
radib radine rafenib ranib rapib relix reotide retinoin ribine ridone rifabutin riluzole rolimus
rolizumab romag roxaban roxine rubicin sartan savir setron sine siran sone sonide stant statin
stigmine stine sulide tacel tacitinib tamide taxel tazone tecan tectan tegravir temozolomide teplase
terol terone thromycin tide tinib tirobane toclax tolimus trazumab trel trexate trexed triptan
tropin tuzumab tylin vadil vaptan vastatin vedotin vidine vir virine vitinib vudine xaban xate ximab
xine zepam zepine zomib zumab
'''.split()
RXEND = r'[a-z]{2,}(?:' + '|'.join(_SUFFIXES) + ')'
MED = re.compile('^'+RXEND+'$')
CODE = re.compile(r'^(?:[a-z]{2,5}\d{3,}[a-z0-9]?|[a-z]\d{4,}|[a-z]{2,4}\d{2}[a-z])$')
TOKEN = re.compile(r'\b[a-z0-9]{3,30}\b')
SEP = re.compile(r'\b([a-z]{1,6})[- ](\d{3,}[a-z]?\b)')
STOP = set('resistant constant distant bromide somatostatin nucleotide interleukin brafv600 anthracycline ozogamicin dipivoxil persistent instant nonresistant growthhormone adenosine aldosterone cholesterol concept cytosine except intestine lysine peptide tyrosine'.split())
NOCODE = re.compile(r'^(?:and|or|for|to|of|as|day|the|not|is|was|with|in|mg|cd|her|brca|braf|at|arm|dose|are|codon|type|grade|a|by|hpv|new|over|about|up|age|from|less|than|under|nt|month|week|s|nct|who|year|stage|cancer|v|group|parts?|class|level|time|after|study|inr|mm|subjects|up|hiv|vitamin|trial|phase|within|area|body|trial|viral|covid|during)\d')

def tokens(text):
    text = SEP.sub(r'\1\2',text.lower())
    return TOKEN.findall(text)


@lru_cache(maxsize=500000)
def maybe_rx(word):
    return word in INFO or (word not in STOP and ((len(word)>=6 and MED.fullmatch(word) is not None) or
                              (CODE.match(word) is not None and not NOCODE.match(word))))


def candidates(text):
    out = []
    for word in tokens(text):
        if maybe_rx(word):
            out.append(word)
    return list(dict.fromkeys(out))


def extract(s):
    out = []
    for brief,official,iv,abstract in zip(s.brief_title, s.official_title.fillna(''),s.intervention,s.brief_summaries):
        d = candidates(brief+' '+official)
        aux = candidates(iv+' '+abstract[:600])
        out.append((d,aux))
    return pd.Series(out,index=s.index)


def info_features(s, meds, years):
    """Evidence of market entry prior to the forecast origin, relative to study age."""
    out = []
    for (a,b),start,t in zip(meds,s.start_date.dt.year.to_numpy(),np.asarray(years)):
        t = int(t)
        def known(x):return x in INFO and INFO[x][0] < t
        def novel(x):return not known(x) and bool(CODE.match(x))
        def age(x):return t-INFO[x][0] if known(x) else 99
        def canonical(xs):
            return list(dict.fromkeys(INFO[x][2] if known(x) else x for x in xs if known(x) or CODE.match(x) or MED.match(x)))
        a, b = canonical(a), canonical(b)
        drugs = a or b
        available = [x for x in drugs if known(x)]
        unknown = [x for x in drugs if not known(x)]
        codes = [x for x in drugs if novel(x)]
        new = [x for x in drugs if age(x)<=t-start+1]
        age1 = age(drugs[0]) if drugs else 99
        age_min = min((age(x) for x in drugs), default=99)
        out.append([len(a),len(drugs), len(available), len(unknown),len(codes),len(unknown)-len(codes), len(new),
              int(bool(available) and not unknown),int(bool(available) and age_min<=4),
              age1, age_min, t-start-age_min,
              max((age(x) for x in available),default=99), int(bool(drugs) and known(drugs[0])),
              int(bool(drugs) and novel(drugs[0])), int(bool(drugs) and not known(drugs[0]) and not novel(drugs[0])),
              int(bool(drugs) and age1<=t-start+1),int(bool(new) and not unknown),
              int(bool(unknown) and not available),int(bool(unknown) and not available)*(t-start),
              min((age(x) for x in b),default=99),len(b)])
    return pd.DataFrame(out,index=s.index,dtype='float32',columns=['rx_'+k for k in (
        'title total familiar unknown codes newinn recent all near age1 age_min diff age_max first codefirst unknownfirst recentfirst recentall onlyunknown unknownyears aux naux').split()])
