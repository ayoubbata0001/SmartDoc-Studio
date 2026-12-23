export type Finish='bw'|'clean'|'color'|'original'
export type Rotation=number|'auto'
export type Paper='a4'|'original'
export type Point=[number,number]
export type Method='auto'|'sensitive'|'lab'|'standard'|'clahe'
export type Scan={
 status:'success'|'not_detected'; width:number;height:number;
 corrected_width?:number;corrected_height?:number;corrected_image?:string;
 method:string;attempted_methods:string[];corners?:Point[];homography?:number[][];
 processing_time_ms?:number;lines_count?:number;rotation?:number;message?:string;orientation_status?:'ocr'|'manual'|'manual_required';finish?:Finish;
 debug:Record<string,string>
}
export type Summary={label:string;count:number;iou:number;detected:number;success:number;time_ms:number;corner_error:number|null;groups:{name:string;count:number;iou:number;detected:number;success:number;time_ms:number}[]}
export type Metrics={versions:Summary[];methods:{method:string;iou:number;success:number;time_ms:number}[];scope:string}
async function checked(r:Response) {
 if(!r.ok){ let message='Erreur HTTP '+r.status; try{const d=await r.json(); if(typeof d.detail==='string')message=d.detail}catch{} throw new Error(message) }
 return r
}
export async function scanFile(file:File,method:Method,rotation:Rotation,corners?:Point[],finish:Finish='bw'):Promise<Scan>{
 const form=new FormData();form.append('file',file);form.append('rotation',String(rotation));form.append('finish',finish)
 if(corners)form.append('corners',JSON.stringify(corners));else form.append('method',method)
 return (await checked(await fetch(corners?'/api/manual':'/api/scan',{method:'POST',body:form}))).json()
}
export async function getMetrics():Promise<Metrics>{return (await checked(await fetch('/api/metrics'))).json()}
export async function getHealth(){return (await checked(await fetch('/api/health'))).json()}
export async function makePDF(uri:string,paper:Paper='a4',searchable=false){
 const blob=await (await fetch(uri)).blob();const form=new FormData();form.append('file',blob,'document.png');form.append('paper',paper);form.append('searchable',String(searchable))
 return (await checked(await fetch('/api/pdf',{method:'POST',body:form}))).blob()
}
export function saveFile(blob:Blob|string,name:string) {
 const url=typeof blob==='string'?blob:URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=name;a.click()
 if(typeof blob!=='string')setTimeout(()=>URL.revokeObjectURL(url),1500)
}

export type DigitalEngine="tesseract"|"vision"|"local_vision"
export type DigitalFamily='serif'|'sans'|'mono'
export type DigitalLine={
 id:string;text:string;x:number;y:number;w:number;h:number;baseline:number;size:number;
 confidence:number;family:DigitalFamily;bold:boolean;italic:boolean;color:string;edited:boolean
}
export type DigitalTable={
 layout?:"grid"|"branches";
 merges?:{row:number;col:number;rowspan:number;colspan:number}[];
 id:string;x:number;y:number;w:number;h:number;rows:string[][];header_rows:number;column_weights:number[];row_weights:number[];uncertain:boolean
}
export type DigitalFigure={
 id:string;x:number;y:number;w:number;h:number;kind:string;shapes:{kind:string;color:string;label:string;x:number;y:number;u:number;v:number}[];uncertain:boolean
}
export type DigitalDraft={
 width:number;height:number;lines:DigitalLine[];rules:{x1:number;y1:number;x2:number;y2:number;color:string}[];
 tables?:DigitalTable[];figures?:DigitalFigure[];
 language:string;warnings:string[];paper:Paper;include_rules:boolean;
 engine?:DigitalEngine;source?:"original"|"rectified";review_required?:boolean;reviewed?:boolean
}
export async function recognizeDigital(file:File,result:Scan|undefined,language='auto',segmentation='auto',engine='tesseract',source='auto',consent=false):Promise<DigitalDraft>{
 if(source==='rectified'&&!result?.corners)throw new Error('Corrigez la perspective avant la reconstruction.')
 const form=new FormData()
 form.append('file',file);form.append('corners',result?.corners?JSON.stringify(result.corners):'')
 form.append('rotation',String(result?.rotation??0));form.append('language',language);form.append('segmentation',segmentation);form.append('engine',engine);form.append('source',source);form.append('consent',String(consent))
 return (await checked(await fetch('/api/digital',{method:'POST',body:form}))).json()
}
export async function digitalPDF(draft:DigitalDraft){
 return (await checked(await fetch('/api/digital/pdf',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(draft)}))).blob()
}

export async function digitalWord(draft:DigitalDraft){
 return (await checked(await fetch('/api/digital/docx',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(draft)}))).blob()
}
