import {useEffect,useRef,useState} from 'react'
import {ScanLine,Scan,FlaskConical,ChartNoAxesCombined,ArrowUpRight,UploadCloud,Plus,Download,FileImage,FileText,CheckCircle2,AlertCircle,LoaderCircle,RotateCcw,RotateCw,SlidersHorizontal,ChevronRight,Trash2,Layers3,Image,CornerUpLeft,RefreshCw,FolderDown,ShieldCheck,Menu,X,Maximize2,Activity,FileJson,Clock,PanelsTopLeft} from 'lucide-react'
import JSZip from 'jszip'
import DigitalEditor from './DigitalEditor'
import {getHealth,getMetrics,makePDF,saveFile,scanFile,digitalPDF,type DigitalDraft,type Finish,type Rotation,type Paper,type Method,type Metrics,type Point,type Scan as ScanResult} from './api'

type Page='scan'|'lab'|'metrics'
type Item={id:string;file:File;url:string;state:'ready'|'running'|'done'|'failed';result?:ScanResult;error?:string;digital?:DigitalDraft}
const methods:{value:Method;name:string;description:string}[]=[
 {value:'auto',name:'Automatique',description:'Sélection robuste des quatre bords du papier'},
 {value:'sensitive',name:'Canny Sensitive',description:'Détection plus sensible des bords'},
 {value:'standard',name:'Canny standard',description:'Seuils fixes 50 / 150'},
 {value:'lab',name:'LAB Color',description:'Segmentation par bords des canaux couleur'},
 {value:'clahe',name:'CLAHE',description:'Renforcement local du contraste'}
]
const labels:Record<string,string>={auto:'Automatique',pro:'Contours multicritères',sensitive:'Canny Sensitive',standard:'Canny standard',lab:'LAB Color',clahe:'CLAHE',manual:'Sélection manuelle'}
const finishLabels:Record<Finish,string>={bw:'Noir et blanc',clean:'Gris nettoyé',color:'Couleur améliorée',original:'Original redressé'}
const pct=(n:number)=>`${(n*100).toFixed(1)} %`
const nameOf=(file:File)=>file.name.replace(/\.[^.]+$/,'')
function AvatarIcon({children,kind=''}:{children:React.ReactNode;kind?:string}){return <span className={'avatar-icon '+kind}>{children}</span>}
function Spinner(){return <LoaderCircle size={16} className="spin"/>}

function Manual({item,onClose,onApply,busy}:{item:Item;onClose:()=>void;onApply:(p:Point[])=>void;busy:boolean}){
 const r=item.result!;const w=r.width,h=r.height
 const [points,setPoints]=useState<Point[]>(r.corners?.map(p=>[...p] as Point)||[[w*.15,h*.15],[w*.85,h*.15],[w*.85,h*.85],[w*.15,h*.85]])
 const svg=useRef<SVGSVGElement>(null);const dragging=useRef<number|null>(null)
 function move(event:React.PointerEvent<SVGSVGElement>){
  if(dragging.current===null||!svg.current)return
  const matrix=svg.current.getScreenCTM();if(!matrix)return
  const v=new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix.inverse())
  const i=dragging.current
  setPoints(old=>old.map((p,j)=>j===i?[Math.max(0,Math.min(w-1,v.x)),Math.max(0,Math.min(h-1,v.y))]:p))
 }
 return <div className="modal-back" onClick={onClose}><div className="modal" role="dialog" aria-modal="true" aria-label="Correction manuelle" onClick={e=>e.stopPropagation()}>
  <div className="modal-head"><div><h2>Ajuster le document</h2><p>Déplacez les quatre coins sur les limites du document.</p></div><button className="icon-btn" disabled={busy} onClick={onClose} aria-label="Fermer"><X/></button></div>
  <div className="manual-stage"><svg ref={svg} viewBox={`0 0 ${w} ${h}`} onPointerMove={move} onPointerUp={()=>dragging.current=null} onPointerCancel={()=>dragging.current=null}>
   <image href={item.url} x="0" y="0" width={w} height={h}/>
   <polygon points={points.map(p=>p.join(',')).join(' ')} fill="#5bdfab" fillOpacity=".14" stroke="#5bdfab" strokeWidth={Math.max(w,h)*.003}/>
   {points.map(([x,y],i)=><g key={i}><circle cx={x} cy={y} r={Math.max(w,h)*.012} fill="#fff" stroke="#107a61" strokeWidth={Math.max(w,h)*.003} style={{cursor:'grab'}} onPointerDown={e=>{dragging.current=i;e.currentTarget.setPointerCapture(e.pointerId)}}/><text x={x} y={y-Math.max(w,h)*.02} fontSize={Math.max(w,h)*.017} fontWeight="bold" fill="#fff" stroke="#173331" strokeWidth={Math.max(w,h)*.0006}>{i+1}</text></g>)}
  </svg></div>
  <div className="modal-foot"><button className="secondary" disabled={busy} onClick={()=>setPoints([[w*.15,h*.15],[w*.85,h*.15],[w*.85,h*.85],[w*.15,h*.85]])}><RefreshCw size={16}/> Réinitialiser</button><button className="primary" disabled={busy} onClick={()=>onApply(points)}>{busy?<Spinner/>:<ScanLine size={17}/>} Appliquer la correction</button></div>
 </div></div>
}

export default function App(){
 const [page,setPage]=useState<Page>('scan')
 const [items,setItems]=useState<Item[]>([])
 const [active,setActive]=useState('')
 const [method,setMethod]=useState<Method>('auto')
 const [rotation,setRotation]=useState<Rotation>('auto')
 const [finish,setFinish]=useState<Finish>('bw')
 const [paper,setPaper]=useState<Paper>('a4')
 const [searchable,setSearchable]=useState(true)
 const [exporting,setExporting]=useState(false)
 const [mode,setMode]=useState<'compare'|'original'|'output'>('compare')
 const [health,setHealth]=useState<{status:string;opencv_version:string;ocr_available?:boolean;digital_languages?:string[];vision_available?:boolean;vision_model?:string;local_vision_available?:boolean;local_vision_status?:string;local_vision_model?:string}|null>(null)
 const [busy,setBusy]=useState(false)
 const [manual,setManual]=useState(false)
 const [digitalId,setDigitalId]=useState('')
 const [drag,setDrag]=useState(false)
 const [notice,setNotice]=useState('')
 const [mobile,setMobile]=useState(false)
 const [metrics,setMetrics]=useState<Metrics|null>(null)
 const [metricError,setMetricError]=useState('')
 const [stage,setStage]=useState('edges')
 const input=useRef<HTMLInputElement>(null)
 const item=items.find(i=>i.id===active)
 const result=item?.result
 const digitalItem=items.find(i=>i.id===digitalId)
 const reconstructed=items.filter(i=>i.digital&&(!i.digital.review_required||i.digital.reviewed))
 const completed=items.filter(i=>i.result?.status==='success')
 useEffect(()=>{let live=true;const check=()=>getHealth().then(h=>{if(live)setHealth(h)}).catch(()=>{if(live)setHealth(null)});check();const id=setInterval(check,8000);return()=>{live=false;clearInterval(id)}},[])
 useEffect(()=>{if(page==='metrics')refreshMetrics()},[page])
 function refreshMetrics(){setMetricError('');getMetrics().then(setMetrics).catch(e=>setMetricError(e.message))}
 function navigate(p:Page){setPage(p);setMobile(false)}
 function add(files:FileList|File[]){
  const valid=Array.from(files).filter(f=>f.type.startsWith('image/')||/\.(jpe?g|png|webp)$/i.test(f.name)).filter(f=>f.size<=20*1024*1024)
  if(valid.length!==files.length)setNotice('Certains fichiers ne sont pas des images valides ou dépassent 20 Mo.')
  if(!valid.length)return
  const next:Item[]=valid.map(f=>({id:crypto.randomUUID(),file:f,url:URL.createObjectURL(f),state:'ready'}))
  setItems(old=>[...old,...next]);setActive(next[0].id);setPage('scan');setMode('compare');setRotation('auto')
 }
 async function demo(){try{const r=await fetch('/demo-document.png');add([new File([await r.blob()],'exemple-synthetique.png',{type:'image/png'})])}catch{setNotice("Impossible de charger l'exemple.")}}
 function select(id:string){setActive(id);setRotation('auto');setMode('compare')}
 function remove(id:string){const target=items.find(i=>i.id===id);if(target)URL.revokeObjectURL(target.url);setItems(o=>o.filter(i=>i.id!==id));if(id===active)setActive(items.find(i=>i.id!==id)?.id||'')}
 async function runOne(target:Item,points?:Point[]){
  setItems(old=>old.map(i=>i.id===target.id?{...i,state:'running',error:undefined}:i))
  try{
   const data=await scanFile(target.file,method,rotation,points,finish)
   setItems(old=>old.map(i=>i.id===target.id?{...i,result:data,digital:undefined,state:data.status==='success'?'done':'failed',error:data.message}:i))
   if(points)setManual(false)
   return data.status==='success'
  }catch(e){const message=e instanceof Error?e.message:'Erreur inattendue';setItems(old=>old.map(i=>i.id===target.id?{...i,state:'failed',result:undefined,error:message}:i));setNotice(message);return false}
 }
 async function run(){if(!item||busy)return;setNotice('');setBusy(true);await runOne(item);setBusy(false)}
 async function batch(){if(busy||!items.length)return;setNotice('');setBusy(true);let count=0;for(const target of items){if(await runOne(target))count++}setBusy(false);setNotice(`${count}/${items.length} documents corrigés.`)}
 async function apply(points:Point[]){if(!item||busy)return;setBusy(true);await runOne(item,points);setBusy(false)}
 async function pdf(){if(!result?.corrected_image||!item||exporting)return;setExporting(true);try{saveFile(await makePDF(result.corrected_image,paper,searchable&&!!health?.ocr_available),nameOf(item.file)+'_scan.pdf')}catch(e){setNotice(String(e))}finally{setExporting(false)}}
 function turn(delta:number){setRotation(r=>{const value=(((r==='auto'?(result?.rotation??0):r)+delta)%360+360)%360;return value===270?-90:value})}
 async function zipDigital(){if(exporting||!reconstructed.length)return;setExporting(true);try{const archive=new JSZip();for(const i of reconstructed){archive.file(i.id.slice(0,5)+'_'+nameOf(i.file)+'_numerique.pdf',await digitalPDF(i.digital!))}saveFile(await archive.generateAsync({type:'blob'}),'smartdoc_documents_numeriques.zip')}catch(e){setNotice(String(e))}finally{setExporting(false)}}
 async function zip(){if(exporting||!completed.length)return;setExporting(true);try{const archive=new JSZip();for(const i of completed){const uri=i.result!.corrected_image!;const filename=i.id.slice(0,5)+'_'+nameOf(i.file);archive.file(filename+'_scan.pdf',await makePDF(uri,paper,searchable&&!!health?.ocr_available))}saveFile(await archive.generateAsync({type:'blob'}),'smartdoc_documents_pdf.zip')}catch(e){setNotice(String(e))}finally{setExporting(false)}}
 const totalSize=item?(item.file.size/1024/1024).toFixed(2)+' Mo':''
 return <div className="shell">
  <aside className={mobile?'sidebar open':'sidebar'}>
   <div className="brand"><span className="brand-mark"><ScanLine size={27}/></span><div><strong>smartdoc<span>.</span></strong><small>STUDIO</small></div><button className="mobile-close icon-btn" onClick={()=>setMobile(false)} aria-label="Fermer le menu"><X/></button></div>
   <div className="nav-label">ESPACE DE TRAVAIL</div>
   <nav>
    <button className={page==='scan'?'nav active':'nav'} onClick={()=>navigate('scan')}><Scan size={19}/> Scanner <ChevronRight className="nav-chevron" size={15}/></button>
    <button className={page==='lab'?'nav active':'nav'} onClick={()=>navigate('lab')}><FlaskConical size={19}/> Laboratoire <ChevronRight className="nav-chevron" size={15}/></button>
    <button className={page==='metrics'?'nav active':'nav'} onClick={()=>navigate('metrics')}><ChartNoAxesCombined size={19}/> Évaluation <ChevronRight className="nav-chevron" size={15}/></button>
   </nav>
   <div className="sidebar-bottom"><div className="local-box"><ShieldCheck size={21}/><strong>Confidentialité locale</strong><p>Vision locale sans envoi de vos documents. Le mode Cloud payant exige votre accord.</p></div><div className="version"><span className={health?'dot online':'dot'}/><span>SmartDoc Engine</span><span>v1.9</span></div></div>
  </aside>
  <main>
   <header className="topbar"><button className="hamburger icon-btn" onClick={()=>setMobile(true)} aria-label="Menu"><Menu/></button><div className="breadcrumb">Workspace <ChevronRight size={14}/> <strong>{page==='scan'?'Scanner':page==='lab'?'Laboratoire':'Évaluation'}</strong></div><div className={health?'health online-status':'health'}><span className={health?'dot online':'dot'}/>{health?'Moteur connecté':'Moteur hors ligne'}</div></header>
   <div className="content">
    {notice&&<div className="toast" role="status"><AlertCircle size={17}/>{notice}<button className="icon-btn" onClick={()=>setNotice('')} aria-label="Fermer"><X size={16}/></button></div>}
    {page==='scan'&&<>
     <div className="page-head"><div><div className="eyebrow"><span className="microdot"/> DOCUMENT INTELLIGENCE</div><h1>Scanner de documents</h1><p>Transformez vos photos en documents propres, redressés et prêts à exporter.</p></div><button className="primary big" disabled={busy} onClick={()=>input.current?.click()}><Plus size={20}/> Nouveau document</button></div>
     <input ref={input} type="file" accept="image/png,image/jpeg,image/webp" multiple hidden onChange={e=>{if(e.target.files)add(e.target.files);e.currentTarget.value=''}}/>
     <section className="quick-stats">
      <div><AvatarIcon><Layers3 size={21}/></AvatarIcon><span><small>Documents</small><b>{items.length.toString().padStart(2,'0')}</b></span></div>
      <div><AvatarIcon kind="green"><CheckCircle2 size={21}/></AvatarIcon><span><small>Corrigés</small><b>{completed.length.toString().padStart(2,'0')}</b></span></div>
      <div><AvatarIcon kind="orange"><Clock size={21}/></AvatarIcon><span><small>Dernier traitement</small><b>{result?.processing_time_ms!==undefined?result.processing_time_ms+' ms':'—'}</b></span></div>
     </section>
     <div className="workspace">
      <section className="panel canvas-panel" onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);if(!busy)add(e.dataTransfer.files)}}>
       <div className="panel-head"><div><h2>Zone de travail</h2><p>{item?item.file.name+' · '+totalSize:'Importez une image ou essayez un exemple.'}</p></div>{item&&<div className="segmented">{(['compare','original','output'] as const).map(x=><button key={x} className={mode===x?'selected':''} onClick={()=>setMode(x)}>{x==='compare'?'Comparer':x==='original'?'Original':'Résultat'}</button>)}</div>}</div>
       {!item?<div className={'empty-stage '+(drag?'dragging':'')}>
        <div className="empty-demo"><img src="/demo-document.png" alt="Exemple original de document synthétique en perspective"/><div className="demo-tag"><span className="dot online"/> Exemple synthétique</div></div>
        <div className="dropbox"><span className="upload-icon"><UploadCloud size={30}/></span><h3>Déposez vos documents ici</h3><p>JPEG, PNG ou WebP • 20 Mo par fichier</p><button className="primary" onClick={()=>input.current?.click()}><Plus size={17}/> Choisir des fichiers</button><button className="text-btn" onClick={demo}>Essayer avec un exemple <ArrowUpRight size={15}/></button></div>
       </div>:<div className={'viewer '+(mode==='compare'?'dual':'single')+(drag?' dragging':'')}>
        {mode!=='output'&&<div className="viewpart"><div className="view-label"><span><Image size={15}/> Original</span><span>{result?result.width+' × '+result.height:'Source'}</span></div><div className="image-stage"><img src={item.url} alt="Document original"/></div></div>}
        {mode!=='original'&&<div className="viewpart"><div className="view-label"><span><ScanLine size={15}/> Document corrigé</span>{result?.status==='success'&&<span className="green-text"><CheckCircle2 size={14}/> Terminé</span>}</div><div className="image-stage">{item.state==='running'?<div className="placeholder"><Spinner/><strong>Correction en cours…</strong></div>:result?.corrected_image?<img src={result.corrected_image} alt="Document corrigé"/>:<div className="placeholder"><ScanLine size={42}/><strong>{item.error?'Correction non disponible':'Prêt à traiter'}</strong><p>{item.error||'Lancez la correction automatique.'}</p>{result?.status==='not_detected'&&<button className="secondary" onClick={()=>setManual(true)}>Ajuster les coins</button>}</div>}</div></div>}
       </div>}
       <div className="canvas-foot"><span><ShieldCheck size={15}/> Correction géométrique locale</span>{result&&<button className="text-btn" onClick={()=>navigate('lab')}>Voir les étapes <ArrowUpRight size={15}/></button>}</div>
      </section>
      <section className="panel settings"><div className="panel-head"><div><h2><SlidersHorizontal size={18}/> Paramètres</h2><p>Configuration du moteur</p></div></div>
       <div className="settings-body"><label>Algorithme</label><select value={method} onChange={e=>setMethod(e.target.value as Method)} disabled={busy}>{methods.map(m=><option key={m.value} value={m.value}>{m.name}</option>)}</select><p className="hint">{methods.find(m=>m.value===method)?.description}</p>
       <div className="rule"/><label>Orientation de sortie</label><div className="rotation-control"><button className="secondary" disabled={busy} onClick={()=>turn(-90)} aria-label="Rotation gauche"><RotateCcw size={18}/></button><b>{rotation==='auto'?'Auto':rotation+'°'}</b><button className="secondary" disabled={busy} aria-label="Rotation droite" onClick={()=>turn(90)}><RotateCw size={18}/></button></div>
       <button className="text-btn auto-rotation" disabled={busy} onClick={()=>setRotation('auto')}>Orientation automatique</button>
       <p className="hint">{health?.ocr_available?'Orientation détectée à partir du texte.':'OCR indisponible : ajustez la rotation avec les flèches.'}</p>
       <div className="rule"/><label>Rendu du document</label><select disabled={busy} value={finish} onChange={e=>setFinish(e.target.value as Finish)}>{Object.entries(finishLabels).map(([value,label])=><option key={value} value={value}>{label}</option>)}</select><p className="hint">Noir et blanc : réduit les ombres et blanchit le papier. Relancez la correction après un changement.</p><div className="rule"/>
       {result&&<div className="result-card"><div className={result.status==='success'?'green-text':'warning-text'}>{result.status==='success'?<CheckCircle2 size={17}/>:<AlertCircle size={17}/>} {result.status==='success'?'Correction terminée':'Détection échouée'}</div><p>Méthode : <b>{labels[result.method]||result.method}</b></p>{result.processing_time_ms!==undefined&&<p>Temps : <b>{result.processing_time_ms} ms</b></p>}{result.corrected_width&&<p>Sortie : <b>{result.corrected_width} × {result.corrected_height}</b></p>}{result.finish&&<p>Rendu : <b>{finishLabels[result.finish]}</b></p>}{result.rotation!==undefined&&<p>Rotation : <b>{result.rotation}°</b></p>}{result.orientation_status==='manual_required'&&<p className="warning-text">Orientation à vérifier manuellement.</p>}</div>}
       <button className="primary wide" disabled={!item||busy||!health} onClick={run}>{busy?<Spinner/>:<ScanLine size={19}/>} {busy?'Traitement…':'Corriger le document'}</button>
       <button className="secondary wide" disabled={!result||busy} onClick={()=>setManual(true)}><Maximize2 size={17}/> Modifier les coins</button>
       <div className="rule"/><label>Reconstruction numérique</label><p className="hint">Crée un fichier Word ou PDF avec cellules modifiables et dessins simples. Vérifiez le contenu avant l’export.</p><button className="primary wide" disabled={!item||busy||exporting||!health} onClick={()=>setDigitalId(item!.id)}><FileText size={17}/> {item?.digital?'Ouvrir le document numérique':'Reconstruire en Word / PDF'}</button>{health&&!health.local_vision_available&&<p className="hint">{health.local_vision_status||"Vérifiez le moteur Ollama."}</p>}
       <div className="rule"/><label>PDF numérisé (image)</label><select value={paper} onChange={e=>setPaper(e.target.value as Paper)}><option value="a4">A4 avec marges</option><option value="original">Dimensions du document</option></select>
       <label className="pdf-option"><input type="checkbox" checked={searchable&&!!health?.ocr_available} disabled={!health?.ocr_available||exporting} onChange={e=>setSearchable(e.target.checked)}/> Texte sélectionnable (OCR)</label>
       {!health?.ocr_available&&<p className="hint">Installez Tesseract pour activer cette option.</p>}
       <div className="exports"><button className="secondary" disabled={!result?.corrected_image||busy} onClick={()=>saveFile(result!.corrected_image!,nameOf(item!.file)+'_corrige.png')}><Download size={16}/> PNG</button><button className="secondary" disabled={!result?.corrected_image||busy||exporting} onClick={pdf}>{exporting?<Spinner/>:<FileText size={16}/>} {exporting?'Export…':'PDF scan'}</button></div>
       {!health&&<p className="warning-text small">Démarrez le backend FastAPI sur le port 8000.</p>}
       </div>
      </section>
     </div>
     <section className="panel queue"><div className="panel-head"><div><h2>Documents de la session <span className="count">{items.length}</span></h2><p>Importez plusieurs images pour les traiter en lot.</p></div><div className="actions"><button className="secondary" onClick={zipDigital} disabled={!reconstructed.length||busy||exporting}><FileText size={16}/> ZIP numériques ({reconstructed.length})</button><button className="secondary" onClick={zip} disabled={!completed.length||busy||exporting}>{exporting?<Spinner/>:<FolderDown size={16}/>} ZIP PDF</button><button className="primary" disabled={!items.length||busy||!health} onClick={batch}><Layers3 size={17}/> Traiter le lot</button></div></div>
     {items.length===0?<div className="empty-list"><FileImage size={22}/><span>Aucun document ajouté.</span><button className="text-btn" onClick={()=>input.current?.click()}>Importer</button></div>:<div className="queue-list">{items.map(i=><div className={'queue-row '+(i.id===active?'current':'')} key={i.id}><button className="queue-select" onClick={()=>select(i.id)}><img src={i.url} alt=""/><span><strong>{i.file.name}</strong><small>{(i.file.size/1024).toFixed(0)} Ko</small></span></button><span className={'status '+i.state}>{i.state==='running'?<Spinner/>:i.state==='done'?<CheckCircle2 size={14}/>:i.state==='failed'?<AlertCircle size={14}/>:<span className="dot"/>}{i.state==='running'?'En cours':i.state==='done'?'Corrigé':i.state==='failed'?'À vérifier':'Prêt'}</span><button className="icon-btn" aria-label={'Supprimer '+i.file.name} disabled={busy} onClick={()=>remove(i.id)}><Trash2 size={17}/></button></div>)}</div>}
     </section>
    </>}
    {page==='lab'&&<>
     <div className="page-head"><div><div className="eyebrow"><span className="microdot"/> VISION PAR ORDINATEUR</div><h1>Laboratoire</h1><p>Inspectez les étapes du traitement et la géométrie projective.</p></div><button className="secondary" onClick={()=>navigate('scan')}><CornerUpLeft size={17}/> Scanner</button></div>
     {!result?<section className="panel lab-empty"><AvatarIcon><FlaskConical size={28}/></AvatarIcon><h2>Aucune analyse disponible</h2><p>Corrigez d'abord un document depuis le scanner.</p><button className="primary" onClick={()=>navigate('scan')}><ScanLine size={17}/> Ouvrir le scanner</button></section>:<>
      <div className="lab-grid"><section className="panel"><div className="panel-head"><div><h2>Pipeline de vision</h2><p>{item?.file.name} · {labels[result.method]||result.method}</p></div></div>
       <div className="stage-tabs">{[['original','Original'],['gray','Niveaux de gris'],['blurred','Flou standard'],['edges','Bords sélectionnés'],['hough','Hough'],['corners','Coins']].map(([key,label],index)=><button key={key} className={stage===key?'stage-tab active':'stage-tab'} onClick={()=>setStage(key)}><span>{index+1}</span>{label}</button>)}</div><div className="lab-image"><img src={result.debug[stage]} alt={'Étape '+stage}/></div><div className="canvas-foot"><span>{result.method==='pro'?'Canny et Hough : références visuelles. Les coins proviennent du détecteur multicritères.':'Le flou standard est une référence ; les bords affichent la méthode sélectionnée.'}</span><button className="text-btn" onClick={()=>saveFile(result.debug[stage],stage+'.png')}>Exporter <Download size={15}/></button></div>
      </section><div className="lab-side"><section className="panel"><div className="panel-head"><div><h2>Diagnostic</h2><p>Résultats de l'analyse</p></div></div><div className="detail-body"><div className="data-row"><span>Algorithme</span><b>{labels[result.method]||result.method}</b></div><div className="data-row"><span>Temps traitement</span><b>{result.processing_time_ms??'—'} ms</b></div><div className="data-row"><span>Segments Hough</span><b>{result.lines_count??'—'}</b></div><div className="data-row"><span>Tentatives</span><b>{result.attempted_methods.length}</b></div><div className="try-list">{result.attempted_methods.map(m=><span key={m}>{labels[m]||m}</span>)}</div></div></section>
       <section className="panel"><div className="panel-head"><div><h2>Homographie H</h2><p>Matrice projective 3 × 3</p></div><button className="icon-btn" disabled={!result.homography} onClick={()=>saveFile(new Blob([JSON.stringify({corners:result.corners,homography:result.homography,rotation:result.rotation},null,2)],{type:'application/json'}),'geometrie.json')} title="Exporter les données"><FileJson size={20}/></button></div>
       <div className="detail-body">{result.homography?<><div className="matrix">{result.homography.flat().map((n,i)=><span key={i}>{n.toPrecision(4)}</span>)}</div><p className="hint">Transformation avant rotation optionnelle.</p></>:<p className="hint">Aucune homographie disponible.</p>}<div className="rule"/><h3>Coordonnées détectées</h3>{result.corners?.map(([x,y],i)=><div key={i} className="data-row"><span>Coin {i+1}</span><b>{x.toFixed(1)}, {y.toFixed(1)}</b></div>)||<p className="hint">Aucun coin détecté.</p>}</div></section></div></div>
     </>}
    </>}
    {page==='metrics'&&<>
     <div className="page-head"><div><div className="eyebrow"><span className="microdot"/> EXPÉRIMENTATION</div><h1>Évaluation scientifique</h1><p>Comparez les performances des algorithmes sur le jeu de développement.</p></div><button className="secondary" onClick={refreshMetrics}><RefreshCw size={17}/> Actualiser</button></div>
     {metricError?<div className="panel lab-empty"><AlertCircle size={30}/><h2>Résultats indisponibles</h2><p>{metricError}</p><button className="primary" onClick={refreshMetrics}>Réessayer</button></div>:!metrics?<div className="panel lab-empty"><Spinner/> Chargement des métriques…</div>:metrics.versions.length===0?<div className="panel lab-empty"><ChartNoAxesCombined size={30}/><h2>Aucun benchmark enregistré</h2><p>Lancez l'évaluation Python puis sauvegardez les résultats dans les dossiers baseline et optimized.</p></div>:<MetricsView metrics={metrics}/>}
    </>}
   </div>
   <footer>SmartDoc Studio <span>·</span> Vision par ordinateur & géométrie projective <span className="footer-right">CPU · OpenCV {health?.opencv_version||'—'}</span></footer>
  </main>
  {digitalItem&&<DigitalEditor key={digitalItem.id} file={digitalItem.file} result={digitalItem.result} initial={digitalItem.digital} paper={paper} languages={health?.digital_languages||[]} visionAvailable={!!health?.vision_available} visionModel={health?.vision_model||''} localVisionAvailable={!!health?.local_vision_available} localVisionStatus={health?.local_vision_status||'Moteur SmartDoc indisponible.'} onChange={d=>setItems(old=>old.map(i=>i.id===digitalItem.id?{...i,digital:d}:i))} onClose={()=>setDigitalId('')}/>}
  {manual&&item&&result&&<Manual item={item} onClose={()=>{if(!busy)setManual(false)}} onApply={apply} busy={busy}/>}
 </div>
}

function MetricsView({metrics}:{metrics:Metrics}){
 const initial=metrics.versions[0],latest=metrics.versions[metrics.versions.length-1]
 const delta=metrics.versions.length>1?(latest.success-initial.success)*100:null
 return <>
  <div className="metrics-stats">{[{title:'Taux de réussite',value:pct(latest.success),sub:delta===null?'Version mesurée':`${delta>=0?'+':''}${delta.toFixed(1)} pts vs baseline`,icon:<CheckCircle2/>},{title:'IoU moyenne',value:latest.iou.toFixed(4),sub:'Intersection / union',icon:<Scan/>},{title:'Temps moyen',value:latest.time_ms.toFixed(2)+' ms',sub:'Pipeline complet mesuré',icon:<Activity/>},{title:'Images évaluées',value:String(latest.count),sub:'Échantillon de développement',icon:<Layers3/>}].map(s=><div className="panel stat-card" key={s.title}><AvatarIcon kind="green">{s.icon}</AvatarIcon><p>{s.title}</p><strong>{s.value}</strong><small>{s.sub}</small></div>)}</div>
  <div className="benchmark-grid"><section className="panel"><div className="panel-head"><div><h2>Progression du pipeline</h2><p>Taux de réussite — seuil IoU ≥ 0,8</p></div></div><div className="bars">{metrics.versions.map((v,i)=><div className="bar-row" key={v.label}><div><strong>{v.label}</strong><b>{pct(v.success)}</b></div><div className="bar-track"><div className={i===0?'bar baseline':'bar optimized'} style={{width:pct(v.success).replace(' ','')}}/></div><small>IoU {v.iou.toFixed(4)} · {v.count} images</small></div>)}</div></section><section className="panel"><div className="panel-head"><div><h2>Performance par document</h2><p>Version {latest.label.toLowerCase()}</p></div></div><div className="bars">{latest.groups.map(g=><div className="bar-row" key={g.name}><div><strong>{g.name}</strong><b>{pct(g.success)}</b></div><div className="bar-track"><div className="bar optimized" style={{width:`${g.success*100}%`}}/></div><small>{g.count} images · IoU {g.iou.toFixed(3)}</small></div>)}</div></section></div>
  <section className="panel metrics-table"><div className="panel-head"><div><h2>Comparaison des prétraitements</h2><p>Expériences enregistrées dans le projet Python</p></div><button className="secondary" onClick={()=>saveFile(new Blob([JSON.stringify(metrics,null,2)],{type:'application/json'}),'benchmark.json')}><Download size={16}/> Exporter</button></div>{metrics.methods.length?<div className="table-wrap"><table><thead><tr><th>Méthode</th><th>IoU moyenne</th><th>Réussite</th><th>Prétraitement + détection</th></tr></thead><tbody>{metrics.methods.map((m,i)=><tr key={m.method}><td><strong>{labels[m.method]||m.method}</strong>{i===0&&<span className="best">Meilleure</span>}</td><td>{m.iou.toFixed(4)}</td><td>{pct(m.success)}</td><td>{m.time_ms.toFixed(2)} ms</td></tr>)}</tbody></table></div>:<p className="detail-body hint">Aucune comparaison disponible.</p>}</section>
  <div className="scientific-note"><AlertCircle size={20}/><div><strong>Protocole d'évaluation</strong><p>{metrics.scope} Les absences de détection sont comptabilisées avec une IoU nulle.</p></div></div>
 </>
}
