import {useEffect,useRef,useState} from 'react'
import {FileText,ScanText,Download,RefreshCw,AlertCircle,CheckCircle2,X,LoaderCircle,Eye,Image as ImageIcon,Type} from 'lucide-react'
import StructureEditor from './StructureEditor'
import {recognizeDigital,digitalPDF,digitalWord,saveFile,type DigitalDraft,type DigitalLine,type DigitalFamily,type DigitalEngine,type Paper,type Scan} from './api'

type Props={
 file:File; result?:Scan; initial?:DigitalDraft; paper:Paper; languages:string[]; visionAvailable:boolean;visionModel:string;localVisionAvailable:boolean;localVisionStatus:string;
 onChange:(d:DigitalDraft)=>void; onClose:()=>void
}
const families:{value:DigitalFamily;label:string}[]=[{value:'serif',label:'Serif (livres, lettres)'},{value:'sans',label:'Sans-serif'},{value:'mono',label:'Monospace (tickets)'}]
const languageNames:Record<string,string>={eng:'Anglais',fra:'Français'}
export default function DigitalEditor({file,result,initial,paper,languages,visionAvailable,visionModel,localVisionAvailable,localVisionStatus,onChange,onClose}:Props){
 const [draft,setDraft]=useState(initial)
 const [busy,setBusy]=useState<'ocr'|'pdf'|null>(null)
 const [error,setError]=useState('')
 const [language,setLanguage]=useState('auto')
 const [segmentation,setSegmentation]=useState('fast')
 const [engine,setEngine]=useState<DigitalEngine>('local_vision')
 const [source,setSource]=useState<'original'|'rectified'|'auto'>(initial?.source||'original')
 const [originalURL,setOriginalURL]=useState('')
 const [selected,setSelected]=useState(initial?.lines[0]?.id||'')
 const [uncertain,setUncertain]=useState(false)
 const [view,setView]=useState<'pdf'|'photo'>(initial?'pdf':'photo')
 const [preview,setPreview]=useState('')
 const [stale,setStale]=useState(false)
 const started=useRef(false)
 const line=draft?.lines.find(l=>l.id===selected)
 const uncertainCount=draft?.lines.filter(l=>l.confidence<75&&!l.edited).length||0
 function update(d:DigitalDraft){const revised={...d,reviewed:false};setDraft(revised);onChange(revised);setStale(true)}
 function review(checked:boolean){if(!draft)return;const revised={...draft,reviewed:checked};setDraft(revised);onChange(revised)}
 function patch(id:string,change:Partial<DigitalLine>){
  if(!draft)return
  update({...draft,lines:draft.lines.map(l=>l.id===id?{...l,...change}:l)})
 }
 async function makePreview(value:DigitalDraft){
  const blob=await digitalPDF(value)
  setPreview(URL.createObjectURL(blob));setStale(false);setView('pdf')
 }
 async function run(){
  if(draft&&!window.confirm('Relancer l’OCR remplacera les modifications de ce document. Continuer ?'))return
  if(engine==='vision'&&!window.confirm('Le mode Vision IA enverra cette image au service OpenAI et utilisera les crédits de votre API. Continuer ?'))return
  setBusy('ocr');setError('')
  try{
   const data=await recognizeDigital(file,result,language,segmentation,engine,source,engine==='vision')
   data.paper=draft?.paper||paper
   update(data);setSelected(data.lines[0]?.id||'');setUncertain(false)
   setBusy('pdf');await makePreview(data)
  }catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(null)}
 }
 async function exportWord(){
  if(!draft||busy||(draft.review_required&&!draft.reviewed))return
  setBusy('pdf');setError('')
  try{saveFile(await digitalWord(draft),file.name.replace(/\.[^.]+$/,'')+'.docx')}
  catch(e){setError(String(e))}finally{setBusy(null)}
 }
 async function exportPdf(download:boolean){
  if(!draft||busy||(download&&draft.review_required&&!draft.reviewed))return
  setBusy('pdf');setError('')
  try{
   const blob=await digitalPDF(draft)
   setPreview(URL.createObjectURL(blob));setStale(false);setView('pdf')
   if(download)saveFile(blob,file.name.replace(/\.[^.]+$/,'')+'_numerique.pdf')
  }catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(null)}
 }
 useEffect(()=>{if(started.current)return;started.current=true;if(initial){void makePreview(initial).catch(e=>setError(String(e)))}},[])
 useEffect(()=>()=>{if(preview)URL.revokeObjectURL(preview)},[preview])
 useEffect(()=>{const url=URL.createObjectURL(file);setOriginalURL(url);return()=>URL.revokeObjectURL(url)},[file])
 const visible=draft?.lines.filter(l=>!uncertain||(l.confidence<75&&!l.edited))||[]
 return <div className="modal-back digital-back">
  <section className="digital-modal" role="dialog" aria-modal="true" aria-label="Reconstruction numérique">
   <header className="digital-header">
    <div className="digital-heading"><span className="avatar-icon green"><ScanText size={22}/></span><div><h2>Reconstruction numérique</h2><p>{file.name} · Texte et tableaux numériques · Word et PDF sans fragments de la photo</p></div></div>
    <button className="icon-btn" disabled={busy!==null} onClick={onClose} aria-label="Fermer"><X size={23}/></button>
   </header>
   <div className="digital-toolbar">
    <div className="digital-field"><label htmlFor="digital-engine">Moteur de lecture</label><select id="digital-engine" value={engine} onChange={e=>{setEngine(e.target.value as DigitalEngine);setSegmentation(e.target.value==='local_vision'?'fast':'auto')}} disabled={!!busy}><option value="local_vision">Vision IA locale (gratuite)</option><option value="tesseract">OCR local (imprimés)</option><option value="vision">Vision IA Cloud (payante)</option></select></div>
    <div className="digital-field"><label htmlFor="digital-source">Source du texte</label><select id="digital-source" value={source} onChange={e=>setSource(e.target.value as 'original'|'rectified'|'auto')} disabled={!!busy}><option value="original">Image entière</option><option value="auto">Automatique</option><option value="rectified" disabled={!result?.corners}>Document redressé</option></select></div>
    <div className="digital-field"><label htmlFor="digital-language">Langue OCR</label><select id="digital-language" value={language} onChange={e=>setLanguage(e.target.value)} disabled={!!busy}><option value="auto">Automatique</option>{(engine==='tesseract'?languages:['eng','fra']).map(l=><option key={l} value={l}>{languageNames[l]||l}</option>)}</select></div>
    <div className="digital-field"><label htmlFor="digital-seg">Mise en page</label><select id="digital-seg" value={segmentation} onChange={e=>setSegmentation(e.target.value)} disabled={!!busy||engine==='vision'}>{engine==='local_vision'?<><option value="fast">Rapide — texte, tableaux et dessins</option><option value="auto">Précis — analyse approfondie</option><option value="text_only">Texte uniquement</option></>:<><option value="auto">Automatique</option><option value="page">Page / colonnes</option><option value="block">Bloc / ticket</option></>}</select></div>
    <button className="secondary digital-run" onClick={run} disabled={!!busy||(engine==='local_vision'?!localVisionAvailable:engine==='vision'?!visionAvailable:!languages.length)}>{busy==='ocr'?<LoaderCircle className="spin" size={17}/>:<RefreshCw size={17}/>} {busy==='ocr'?'Analyse de la mise en page et lecture…':draft?'Relancer la lecture':'Reconstruire'}</button>
    {draft&&<div className="digital-stats"><span>{draft.lines.length} textes · {draft.tables?.filter(t=>t.layout!=="branches").length||0} tableaux · {(draft.figures?.length||0)+(draft.tables?.filter(t=>t.layout==="branches").length||0)} schémas / dessins</span><span className={uncertainCount?'digital-warning':'green-text'}>{uncertainCount? <AlertCircle size={16}/>:<CheckCircle2 size={16}/>} {uncertainCount} à vérifier</span></div>}
   </div>
   {error&&<div role="alert" className="digital-alert"><AlertCircle size={18}/>{error}</div>}
   {engine==='local_vision'&&<div className="digital-alert"><AlertCircle size={18}/>{localVisionStatus||'Vérification du moteur Ollama…'} {localVisionAvailable?'La lecture manuscrite peut prendre plusieurs minutes.':''}</div>}
   {engine==='vision'&&<div className="digital-alert"><AlertCircle size={18}/>{visionAvailable?'Vision IA ('+visionModel+') : envoi explicite de la photo, API facturée à l’usage.':'Vision IA non configurée : ajoutez OPENAI_API_KEY dans le terminal du backend puis redémarrez-le.'}</div>}
   {engine==='tesseract'&&!languages.length&&<div className="digital-alert"><AlertCircle size={18}/> Installez Tesseract et les modèles de langues, puis redémarrez le serveur.</div>}
   {draft?.warnings?.length? <div className="digital-alert"><AlertCircle size={18}/><span>{draft.warnings.join(' ')}</span></div>:null}
   <div className="digital-body">
    <div className="digital-preview">
     <div className="digital-pane-head"><div><h3>Aperçu du document</h3><p>{stale?'Aperçu à actualiser':'PDF composé en texte et tableaux numériques'}</p></div><div className="segmented"><button className={view==='photo'?'selected':''} onClick={()=>setView('photo')}><ImageIcon size={15}/> Source</button><button className={view==='pdf'?'selected':''} onClick={()=>setView('pdf')}><FileText size={15}/> Numérique</button></div></div>
     <div className="digital-canvas">
      {view==='photo'?<img src={((draft?.source||source)==='rectified'&&result?.corrected_image)?result.corrected_image:originalURL} alt="Document source à comparer au texte"/>:preview?<iframe title="Aperçu du PDF numérique" src={preview+'#toolbar=0'}/>:<div className="digital-loading"><span className="avatar-icon green">{busy?<LoaderCircle className="spin" size={28}/>:<FileText size={28}/>}</span><h3>{busy==='ocr'?'Reconnaissance du texte…':busy==='pdf'?'Composition du PDF…':'Aucun aperçu'}</h3><p>{busy?engine==='local_vision'?'La reconnaissance locale peut prendre plusieurs minutes.':'La reconnaissance peut prendre plusieurs secondes.':'Lancez la reconstruction pour obtenir une page numérique.'}</p></div>}
     </div>
    </div>
    <div className="digital-editor">
     <div className="digital-pane-head"><div><h3>Vérification du document</h3><p>Corrigez le texte, les cellules et les dessins.</p></div></div>
     {draft&&<><div className="digital-options">
      <div className="digital-field"><label htmlFor="digital-paper">Page</label><select id="digital-paper" value={draft.paper} disabled={!!busy} onChange={e=>update({...draft,paper:e.target.value as Paper})}><option value="a4">A4</option><option value="original">Proportions d'origine</option></select></div>
      <div className="digital-field"><label htmlFor="digital-font">Police globale</label><select id="digital-font" value="" disabled={!!busy} onChange={e=>{if(e.target.value)update({...draft,lines:draft.lines.map(l=>({...l,family:e.target.value as DigitalFamily}))})}}><option value="">Changer la police…</option>{families.map(f=><option key={f.value} value={f.value}>{f.label}</option>)}</select></div>
      <label className="digital-check"><input type="checkbox" checked={draft.include_rules} onChange={e=>update({...draft,include_rules:e.target.checked})} disabled={!!busy}/> Traits vectoriels</label>
      <label className="digital-check"><input type="checkbox" checked={uncertain} onChange={e=>setUncertain(e.target.checked)}/> Incertitudes seulement</label>
     </div>
     {line&&<div className="digital-selected"><Type size={16}/><span>Bloc sélectionné</span><select aria-label="Police du bloc" value={line.family} disabled={!!busy} onChange={e=>patch(line.id,{family:e.target.value as DigitalFamily})}>{families.map(f=><option key={f.value} value={f.value}>{f.label}</option>)}</select><button className={'digital-style '+(line.bold?'active':'')} disabled={!!busy} onClick={()=>patch(line.id,{bold:!line.bold})} aria-label="Gras" aria-pressed={line.bold}><b>B</b></button><button className={'digital-style '+(line.italic?'active':'')} disabled={!!busy} onClick={()=>patch(line.id,{italic:!line.italic})} aria-label="Italique" aria-pressed={line.italic}><i>I</i></button><input type="color" aria-label="Couleur du texte" value={line.color} disabled={!!busy} onChange={e=>patch(line.id,{color:e.target.value})}/><button className="digital-style" title="Diminuer la taille" disabled={!!busy||line.size<=3} onClick={()=>patch(line.id,{size:line.size*.92})}>A−</button><button className="digital-style" title="Augmenter la taille" disabled={!!busy||line.size>=7000} onClick={()=>patch(line.id,{size:line.size*1.08})}>A+</button></div>}
     <div className="digital-lines">
      <StructureEditor draft={draft} sourceUrl={originalURL} disabled={!!busy} onChange={update} onError={setError}/>
      {visible.length===0?<div className="digital-empty">Aucune ligne à vérifier dans ce filtre.</div>:visible.map(l=><div key={l.id} className={'digital-line '+(l.id===selected?'selected':'')} onClick={()=>setSelected(l.id)}>
       <div className="digital-line-meta"><small>Bloc {l.id.replace('l','')}</small><span className={l.edited?'green-text':l.confidence<75?'digital-warning':'muted'}>{l.edited?'Vérifié':draft.engine!=='tesseract'?(l.confidence<75?'Illisible / à vérifier':'À relire'):l.confidence<75?'À vérifier · '+Math.round(l.confidence)+' %':'OCR '+Math.round(l.confidence)+' %'}</span>{!l.edited&&<button className="text-btn" disabled={!!busy} onClick={()=>patch(l.id,{edited:true})}>Valider</button>}</div>
       <textarea aria-label={'Texte du bloc '+l.id} rows={l.text.length>90?3:2} value={l.text} disabled={!!busy} onFocus={()=>setSelected(l.id)} onChange={e=>patch(l.id,{text:e.target.value,edited:true})}/>
      </div>)}
     </div></>}
     {!draft&&<div className="digital-empty">Les blocs de texte apparaîtront ici après reconnaissance.</div>}
    </div>
   </div>
   {draft?.review_required&&<div className="digital-review"><label><input type="checkbox" checked={!!draft.reviewed} onChange={e=>review(e.target.checked)} disabled={!!busy}/> J’ai vérifié le texte, les cellules et les illustrations avec la source.</label></div>}
   <footer className="digital-footer"><div className="digital-note"><AlertCircle size={18}/><span>Vérifiez les valeurs, les cellules et les dessins. Les photos ne sont pas incorporées.</span></div><div className="digital-buttons"><button className="primary" disabled={!draft||!!busy||!!(draft.review_required&&!draft.reviewed)||!(draft.lines.length||draft.tables?.length||draft.figures?.length)} onClick={exportWord}><Download size={17}/> Word (.docx)</button><button className="secondary" disabled={!draft||!!busy} onClick={()=>exportPdf(false)}><Eye size={16}/> Actualiser l’aperçu</button><button className="primary" disabled={!draft||!!busy||(!draft.lines.some(l=>l.text.trim())&&!draft.tables?.some(t=>t.rows.some(r=>r.some(c=>c.trim())))&&!draft.figures?.length)||(draft.review_required&&!draft.reviewed)} onClick={()=>exportPdf(true)}>{busy==='pdf'?<LoaderCircle size={17} className="spin"/>:<Download size={17}/>} PDF numérique</button></div></footer>
  </section>
 </div>
}
